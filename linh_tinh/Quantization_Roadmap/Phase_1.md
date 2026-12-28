# Kiểu dữ liệu và cách tính VRAM cho LLM

> **Ý chính:** model là hàng tỷ con số. Lưu mỗi số bằng ít bit hơn thì nhẹ hơn, nhưng kém chính xác hơn.

## Mục lục

1. [Máy tính lưu số thực thế nào](#1-máy-tính-lưu-số-thực-thế-nào)
2. [Nhìn số bit, đoán tính chất](#2-nhìn-số-bit-đoán-tính-chất)
3. [Vì sao LLM chuộng BF16 hơn FP16](#3-vì-sao-llm-chuộng-bf16-hơn-fp16)
4. [Quantization: nén xuống 8 hoặc 4 bit](#4-quantization-nén-xuống-8-hoặc-4-bit)
5. [VRAM gồm những gì](#5-vram-gồm-những-gì)
6. [Ví dụ trọn vẹn](#6-ví-dụ-trọn-vẹn)
7. [Đọc số đo thực tế](#7-đọc-số-đo-thực-tế)
8. [Khi nào dùng kiểu nào](#8-khi-nào-dùng-kiểu-nào)
9. [Những chỗ dễ nhầm](#9-những-chỗ-dễ-nhầm)
10. [Nhớ nhanh](#10-nhớ-nhanh)

---

## 1. Máy tính lưu số thực thế nào

Giống cách viết số khoa học, nhưng dùng hệ 2. Ví dụ **6,5 = 1,625 × 2²**:

| Phần | Vai trò | Với số 6,5 |
|---|---|---|
| Dấu | Âm hay dương | Dương |
| Exponent | Số **to hay nhỏ** | 2 |
| Mantissa | Số **mịn hay thô** | phần 0,625 |

Cách mỗi kiểu chia số bit (`S` = dấu, `E` = exponent, `M` = mantissa):

```text
FP32   S EEEEEEEE MMMMMMMMMMMMMMMMMMMMMMM    1 + 8 + 23 = 32 bit
FP16   S EEEEE MMMMMMMMMM                    1 + 5 + 10 = 16 bit
BF16   S EEEEEEEE MMMMMMM                    1 + 8 + 7  = 16 bit
```

INT8, INT4 và NF4 không chia như vậy. Chúng chỉ lưu một mã 8 bit hoặc 4 bit, kèm một scale dùng chung cho cả nhóm.

## 2. Nhìn số bit, đoán tính chất

Gọi `E` là số bit exponent, `M` là số bit mantissa:

```text
Max                 ≈ 2^(2^(E-1))
Độ mịn quanh 1      = 1 / 2^M
Số chuẩn nhỏ nhất   ≈ 4 / Max
```

**Ví dụ với FP16** (E = 5, M = 10):

- Max ≈ 2^(2^4) = 2^16 ≈ 65.000 (chính xác là 65.504)
- Độ mịn = 1/1.024 ≈ 0,001
- Số chuẩn nhỏ nhất ≈ 4/65.536 ≈ 0,00006

| Kiểu | Byte | Max | Số chuẩn nhỏ nhất | Độ mịn quanh 1 |
|---|---|---|---|---|
| FP32 | 4 | 3,4×10³⁸ | 1,2×10⁻³⁸ | 0,0000001 |
| FP16 | 2 | **65.504** | 0,00006 | 0,001 |
| BF16 | 2 | 3,4×10³⁸ | 1,2×10⁻³⁸ | 0,008 |

**Số chuẩn nhỏ nhất** là số dương bé nhất vẫn được lưu với đầy đủ độ chính xác. Nhỏ hơn mức này, số kém chính xác dần rồi thành 0.

**Số càng lớn thì vạch càng thưa.** Quanh 257, BF16 chỉ có vạch 256 và 258, nên 257 bị làm tròn thành 256.

## 3. Vì sao LLM chuộng BF16 hơn FP16

| Số gốc | FP16 | BF16 |
|---|---|---|
| 70.000 | **inf** (hỏng) | 70.144 |
| 0,00000001 | **0** (mất) | ≈ 0,00000001 |
| 257 | 257 | 256 (lệch chút) |

- **Không tràn số:** activation vượt 65.504 thành `inf` trong FP16, dễ sinh ra `NaN` và hỏng output.
- **Không mất gradient nhỏ:** gradient quá bé thành 0 trong FP16, khiến weights không được cập nhật.
- **Dễ đổi từ FP32:** hai kiểu có cùng số bit exponent, BF16 chỉ bỏ bớt bit mantissa.

Model chịu được sai lệch nhỏ, nhưng không chịu được `inf` hay gradient bằng 0. BF16 đổi độ mịn lấy sự an toàn.

## 4. Quantization: nén xuống 8 hoặc 4 bit

### Quy trình chung

Ta chỉ lưu **mã của vạch gần nhất**, kèm một **scale** để khôi phục:

1. Lấy một nhóm weights, ví dụ 64 số.
2. Tìm số có độ lớn lớn nhất làm scale.
3. Chia cả nhóm cho scale, đưa về −1 đến 1.
4. Tìm vạch gần nhất và lưu mã của nó.
5. Khi dùng: tra mã ra vạch, rồi nhân lại với scale.

### INT4 và NF4 khác nhau ở bộ vạch

```text
INT4  |---|----|---|---|---|----|---|---|----|---|---|---|----|---|
NF4   |--------|----|---|--|--|--|--|-|--|-|--|--|---|----|-------|
      -1                            0                             1
```

- **INT4:** vạch cách đều.
- **NF4:** vạch dày gần 0, thưa ở hai đầu. Nó hợp với LLM vì weights thường tập trung quanh 0.

### Ví dụ với scale = 0,80

| Gốc | INT8 | INT4 | NF4 |
|---|---|---|---|
| 0,05 | 0,050 | **0** | 0,064 |
| 0,33 | 0,328 | 0,343 | 0,353 |
| 0,70 | 0,699 | 0,686 | **0,80** |

- **INT8** có rất nhiều vạch nên gần như không mất gì.
- **INT4** dễ làm mất số nhỏ.
- **NF4** giữ số nhỏ tốt hơn, nhưng thô ở số lớn.

### Cần nhớ về NF4

- Bộ 16 vạch **cố định cho mọi model**, chỉ scale thay đổi theo nhóm.
- Nó không biến weights thành phân phối chuẩn, chỉ giả định weights gần giống vậy.
- Khi tính toán, weights được đổi về BF16. NF4 giúp tiết kiệm VRAM, không tự làm model nhanh hơn.

### Outlier

Một số quá lớn kéo scale lên và ép các số còn lại về 0. Weight dương nhỏ hơn mức dưới đây sẽ thành 0:

| Số lớn nhất trong nhóm | INT4 | NF4 |
|---|---|---|
| 0,8 | dưới 0,057 | dưới 0,032 |
| 2 | dưới 0,143 | dưới 0,080 |
| 8 | dưới 0,571 | dưới 0,318 |

NF4 đỡ hơn nhưng không miễn nhiễm. Chia nhóm nhỏ giúp thiệt hại chỉ nằm trong một nhóm.

### Double quantization

Nén luôn cả scale, giảm từ 4,5 xuống khoảng 4,13 bit mỗi tham số.

## 5. VRAM gồm những gì

```text
Tổng VRAM = Weights + KV cache + Overhead
```

### Weights: cố định

```text
Weights (GB) = Số tỷ tham số × Số byte mỗi tham số
```

| | FP16/BF16 | INT8 | 4-bit lý thuyết | NF4 thực tế |
|---|---|---|---|---|
| Nhân với | 2 | 1 | 0,5 | **≈ 0,65** |

**Ví dụ:** Llama 8B ở FP16: 8 × 2 = 16 GB.

NF4 thực tế nặng hơn lý thuyết vì embedding và norm vẫn ở 16-bit, và phải lưu thêm scale.

### KV cache: tăng theo hội thoại

Đây là "ghi chú" về các token đã đọc, để model khỏi tính lại.

```text
KV mỗi token = 2 × Số lớp × Số KV head × head_dim × Số byte
KV cache     = KV mỗi token × Số token × Số người dùng
```

Số 2 là cho Key và Value.

**Ví dụ:** Llama-3.1-8B: 2 × 32 × 8 × 128 × 2 = 131.072 byte = **128 KiB** mỗi token.

- 1 người, 8K token: 1 GiB
- 10 người, mỗi người 8K token: 10 GiB

| Model | KV mỗi token | 8K token | 32K token |
|---|---|---|---|
| Qwen2.5-1.5B | 28 KiB | 0,22 GiB | 0,88 GiB |
| Qwen2.5-3B | 36 KiB | 0,28 GiB | 1,13 GiB |
| Llama-3.1-8B | 128 KiB | 1 GiB | 4 GiB |
| Qwen2.5-32B | 256 KiB | 2 GiB | 8 GiB |

> Nén weights xuống NF4 **không** làm KV cache nhỏ đi, vì mặc định nó vẫn ở 16-bit.

### Overhead: phần phụ

Gồm CUDA context, activation tạm và bộ nhớ PyTorch giữ sẵn. Có thể nhẩm 0,5–1 GB.

### Hệ số 1,2

```text
Tổng VRAM (GB) ≈ Số tỷ tham số × (Số bit / 8) × 1,2
```

| Model | FP16 | INT8 | 4-bit |
|---|---|---|---|
| 3B | 7,2 GB | 3,6 GB | 1,8 GB |
| 8B | 19,2 GB | 9,6 GB | 4,8 GB |
| 32B | 76,8 GB | 38,4 GB | 19,2 GB |

Cách này tạm ổn với một người dùng, context ngắn, model cỡ vừa ở 8 hoặc 16-bit. Khi context dài, nhiều người dùng, model nhỏ hoặc 4-bit, hãy tính từng phần.

## 6. Ví dụ trọn vẹn

Một người dùng, overhead giả định 0,6 GiB:

| | Qwen2.5-1.5B, BF16, 4K token | Qwen2.5-32B, NF4, 8K token |
|---|---|---|
| Weights | 2,88 GiB | 17,9 GiB |
| KV cache | 0,11 GiB | 2,0 GiB |
| Overhead | 0,6 GiB | 0,6 GiB |
| **Tổng** | **≈ 3,6 GiB** | **≈ 20,5 GiB** |
| GPU | 4 GB: vừa nhưng sát | 24 GB: vừa |

Nếu tăng Qwen2.5-32B lên 32K token, KV cache thành 8 GiB và tổng là 26,5 GiB: **không còn vừa 24 GB** dù weights không đổi.

## 7. Đọc số đo thực tế

| Chỉ số | Bao gồm |
|---|---|
| `torch.cuda.memory_allocated()` | Tensor đang dùng, gồm weights và KV cache |
| `torch.cuda.memory_reserved()` | Phần trên + bộ nhớ PyTorch giữ sẵn |
| `nvidia-smi` | CUDA context + `reserved` + chương trình khác |

- `nvidia-smi` luôn cao hơn `memory_allocated()`, và không giảm ngay khi xóa tensor.
- `nvidia-smi` dùng MiB, còn công thức ra GB: 3,09 GB = 2,88 GiB = 2.944 MiB.

## 8. Khi nào dùng kiểu nào

| Kiểu | Dùng khi |
|---|---|
| FP32 | Cần độ chính xác cao, ít dùng để chạy LLM |
| BF16 | Mặc định để train và chạy, nếu đủ VRAM |
| FP16 | GPU cũ không hỗ trợ BF16 |
| INT8 | Muốn giảm nửa VRAM mà gần như giữ nguyên chất lượng |
| INT4 (GPTQ, AWQ) | Phục vụ model với VRAM hạn chế |
| NF4 | Fine-tune bằng QLoRA trên GPU nhỏ |

## 9. Những chỗ dễ nhầm

| ❌ Nhầm | ✅ Đúng |
|---|---|
| BF16 chính xác hơn FP16 | BF16 **thô hơn**, nhưng chứa dải số rộng hơn |
| Mantissa quyết định số chuẩn nhỏ nhất | **Exponent** quyết định cả max lẫn số chuẩn nhỏ nhất |
| NF4 miễn nhiễm với outlier | NF4 chỉ **đỡ hơn** INT4 |
| Nén weights thì KV cache cũng nhỏ đi | KV cache mặc định vẫn ở 16-bit |
| Weights vừa GPU là chạy được | Còn phải chừa chỗ cho **KV cache và overhead** |

## 10. Nhớ nhanh

1. Exponent = to nhỏ, mantissa = mịn thô.
2. BF16 an toàn hơn, FP16 mịn hơn.
3. INT4 vạch đều, NF4 vạch dày gần 0.
4. FP16 ×2, INT8 ×1, NF4 ×0,65.
5. Weights đứng yên, KV cache tăng theo token và số người.
