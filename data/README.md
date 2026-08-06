# data/

这个目录在版本库里是空的(只有本文件)。训练数据体积约 20 GB,不可能入库。

本机上这里是三个软链:

| 路径 | 大小 | 内容 |
|---|---|---|
| `fineweb_train.bin` | 19 GB | 10B token 训练流,uint16 |
| `fineweb_valid.bin` | 98 MB | 验证集,`--val-frac 0.005` 切出 |
| `tokenizers/` | 1.1 MB | 32000 词表的 BPE tokenizer |

都指向 `/data/heyuhang/Mini-LLM-Systems/assignment1-basics/out/`。

## 换机器 / 重新生成

```bash
# 1. 下载 FineWeb-Edu sample-10BT 的 parquet 到 data/fineweb_raw/
# 2. tokenize(单机多进程,约数小时)
uv run python scripts/encode_fineweb.py \
  --parquet-dir data/fineweb_raw/sample/10BT \
  --out-dir data --prefix fineweb --val-frac 0.005
```

`.bin` 是 uint16 裸 token 流,靠 `np.memmap` 读取,所以文件本身不含元信息——
**词表大小必须和 tokenizer 一致(32000)**,不匹配时不会报错,只会训出垃圾。
