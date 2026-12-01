# Pretrained encoders

The expected pretrained encoder layout is:

```text
pretrained/
├── ImageMol/
│   └── ImageMol.pth.tar
└── MolFormer_XL_both_10pct/
    ├── model.safetensors
    ├── config.json
    ├── tokenizer.json
    ├── tokenizer_config.json
    ├── special_tokens_map.json
    ├── vocab.json
    ├── modeling_molformer.py
    └── configuration_molformer.py
```

These encoders are used when extracting or regenerating the ImageMol and
MolFormer feature caches. When cached features are available, inference does
not need to reload these encoder weights.

## Download links

- ImageMol: [official pretrained checkpoint](https://drive.google.com/file/d/1wQfby8JIhgo3DxPvFeHXPc14wS-b4KB5/view?usp=sharing)
  from [HongxinXiang/ImageMol](https://github.com/HongxinXiang/ImageMol)
- MolFormer: [IBM MoLFormer-XL-both-10pct](https://huggingface.co/ibm/MoLFormer-XL-both-10pct)
  from [IBM/MoLFormer](https://github.com/IBM/molformer)
