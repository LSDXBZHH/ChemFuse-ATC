from __future__ import annotations

import numpy as np
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.rdchem import BondDir, BondStereo, BondType, ChiralType, HybridizationType
from torch_geometric.data import Data


RDLogger.DisableLog("rdApp.warning")


def morgan_fingerprint(smiles: str, radius: int = 2, n_bits: int = 2048, use_chirality: bool = False, generator=None) -> np.ndarray:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return np.zeros(n_bits, dtype=np.float32)
    if generator is None:
        generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits, includeChirality=use_chirality)
    fp = generator.GetFingerprint(mol)
    arr = np.zeros((n_bits,), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def build_morgan_matrix(smiles: list[str], radius: int = 2, n_bits: int = 2048, use_chirality: bool = False) -> np.ndarray:
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits, includeChirality=use_chirality)
    return np.stack([morgan_fingerprint(s, radius, n_bits, use_chirality, generator) for s in smiles], axis=0).astype(np.float32)


def _atomic_number_idx(z: int) -> int:
    return z if 1 <= z <= 118 else 0


def _degree_idx(v: int) -> int:
    return v if 0 <= v <= 5 else 6


def _formal_charge_idx(v: int) -> int:
    return {-2: 0, -1: 1, 0: 2, 1: 3, 2: 4}.get(int(v), 5)


def _hcount_idx(v: int) -> int:
    return v if 0 <= v <= 4 else 5


def _hyb_idx(v) -> int:
    mapping = {
        HybridizationType.SP: 0,
        HybridizationType.SP2: 1,
        HybridizationType.SP3: 2,
        HybridizationType.SP3D: 3,
        HybridizationType.SP3D2: 4,
    }
    return mapping.get(v, 5)


def _chirality_idx(v) -> int:
    mapping = {
        ChiralType.CHI_UNSPECIFIED: 0,
        ChiralType.CHI_TETRAHEDRAL_CW: 1,
        ChiralType.CHI_TETRAHEDRAL_CCW: 2,
    }
    return mapping.get(v, 3)


def _bond_type_idx(v) -> int:
    mapping = {BondType.SINGLE: 0, BondType.DOUBLE: 1, BondType.TRIPLE: 2, BondType.AROMATIC: 3}
    return mapping.get(v, 4)


def _bond_stereo_idx(v) -> int:
    mapping = {
        BondStereo.STEREONONE: 0,
        BondStereo.STEREOANY: 1,
        BondStereo.STEREOZ: 2,
        BondStereo.STEREOE: 3,
        BondStereo.STEREOCIS: 4,
        BondStereo.STEREOTRANS: 5,
    }
    return mapping.get(v, 6)


def _bond_dir_idx(v) -> int:
    mapping = {
        BondDir.NONE: 0,
        BondDir.ENDUPRIGHT: 1,
        BondDir.ENDDOWNRIGHT: 2,
        BondDir.EITHERDOUBLE: 3,
        BondDir.BEGINWEDGE: 4,
    }
    return mapping.get(v, 5)


def build_graph(smiles: str) -> Data | None:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None or mol.GetNumAtoms() == 0:
        return None

    atom_fields = []
    for atom in mol.GetAtoms():
        atom_fields.append(
            {
                "atomic_num": _atomic_number_idx(atom.GetAtomicNum()),
                "chirality": _chirality_idx(atom.GetChiralTag()),
                "degree": _degree_idx(atom.GetTotalDegree()),
                "formal_charge": _formal_charge_idx(atom.GetFormalCharge()),
                "hcount": _hcount_idx(atom.GetTotalNumHs(includeNeighbors=True)),
                "hybridization": _hyb_idx(atom.GetHybridization()),
                "aromatic": int(atom.GetIsAromatic()),
                "ring": int(atom.IsInRing()),
                "mass": float(atom.GetMass() / 200.0),
            }
        )

    edge_index = []
    edge_fields = []
    for bond in mol.GetBonds():
        a = bond.GetBeginAtomIdx()
        b = bond.GetEndAtomIdx()
        fields = {
            "bond_type": _bond_type_idx(bond.GetBondType()),
            "bond_stereo": _bond_stereo_idx(bond.GetStereo()),
            "bond_dir": _bond_dir_idx(bond.GetBondDir()),
            "bond_conjugated": int(bond.GetIsConjugated()),
            "bond_ring": int(bond.IsInRing()),
        }
        edge_index.extend([[a, b], [b, a]])
        edge_fields.extend([fields, fields])

    for i in range(mol.GetNumAtoms()):
        edge_index.append([i, i])
        edge_fields.append(
            {
                "bond_type": 4,
                "bond_stereo": 6,
                "bond_dir": 5,
                "bond_conjugated": 0,
                "bond_ring": int(mol.GetAtomWithIdx(i).IsInRing()),
            }
        )

    edge_index_t = torch.tensor(np.asarray(edge_index, dtype=np.int64).T, dtype=torch.long)
    data = Data(edge_index=edge_index_t, num_nodes=mol.GetNumAtoms(), smiles=str(smiles))
    for key in ["atomic_num", "chirality", "degree", "formal_charge", "hcount", "hybridization", "aromatic", "ring"]:
        data[key] = torch.tensor([row[key] for row in atom_fields], dtype=torch.long)
    data["mass"] = torch.tensor([row["mass"] for row in atom_fields], dtype=torch.float32)
    for key in ["bond_type", "bond_stereo", "bond_dir", "bond_conjugated", "bond_ring"]:
        data[key] = torch.tensor([row[key] for row in edge_fields], dtype=torch.long)
    return data

