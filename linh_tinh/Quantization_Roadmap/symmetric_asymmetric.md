# Symmetric/Asymmetric và Per-tensor/Per-channel/Per-group

> **Ý chính:** nén (quantization) là làm tròn số thực về vạch gần nhất trên một cây thước.
> - **Symmetric hay asymmetric:** cây thước **đặt ở đâu**?
> - **Per-tensor, per-channel hay per-group:** **bao nhiêu số dùng chung** một cây thước?

## Mục lục

1. [Kiến thức nền](#1-kiến-thức-nền)
2. [Symmetric](#2-symmetric)
3. [Asymmetric](#3-asymmetric)
4. [So sánh symmetric và asymmetric](#4-so-sánh-symmetric-và-asymmetric)
5. [Per-tensor, per-channel, per-group](#5-per-tensor-per-channel-per-group)
6. [Vì sao outlier phá hỏng cả ma trận](#6-vì-sao-outlier-phá-hỏng-cả-ma-trận)
7. [Vì sao 4-bit cần per-group](#7-vì-sao-4-bit-cần-per-group)
8. [Chi phí của per-group](#8-chi-phí-của-per-group)
9. [Code tự kiểm chứng](#9-code-tự-kiểm-chứng)
10. [Những chỗ dễ nhầm](#10-những-chỗ-dễ-nhầm)
11. [Trả lời phỏng vấn](#11-trả-lời-phỏng-vấn)

---

## 1. Kiến thức nền

### Bốn từ cần biết

| Từ | Nghĩa |
|---|---|
| **Số thực** | Giá trị gốc, ví dụ 0,33 |
| **Mã** | Số nguyên được lưu trong máy. INT4 có 16 mã, INT8 có 256 mã |
| **Scale** | Khoảng cách giữa hai vạch liền nhau trên thước |
| **Zero-point (zp)** | Mã ứng với số thực 0 |

### Quy tắc quan trọng nhất

> Số thực bị làm tròn về vạch gần nhất, nên **sai tối đa nửa vạch, tức scale / 2**.
> Scale càng lớn thì vạch càng thưa và sai số càng lớn.

Hai phần còn lại của tài liệu đều xoay quanh một việc: **giữ cho scale nhỏ**.

---

## 2. Symmetric

**Thước luôn cân quanh số 0**, trải từ −max|x| đến +max|x|. Với INT4, mã chạy từ −7 đến 7.

```text
scale     = max(|x|) / 7
mã        = round(x / scale)
khôi phục = mã × scale
```

Số thực 0 luôn là mã 0, nên chỉ cần lưu scale.

**Ví dụ:** nén `[−0,80; −0,20; 0,05; 0,33]`

- max|x| = 0,80
- scale = 0,80 / 7 ≈ 0,1143

| Gốc | x / scale | Mã | Khôi phục | Sai |
|---|---|---|---|---|
| −0,80 | −7 | −7 | −0,80 | 0 |
| −0,20 | −1,75 | −2 | −0,229 | 0,029 |
| 0,05 | 0,44 | 0 | **0** | 0,05 |
| 0,33 | 2,89 | 3 | 0,343 | 0,013 |

**Vì sao không dùng mã −8?** INT4 có 16 mã, từ −8 đến 7. Bỏ mã −8 thì hai phía có số vạch bằng nhau và công thức đơn giản hơn.

---

## 3. Asymmetric

**Thước bám theo dữ liệu**, trải từ min đến max. Với INT4, mã chạy từ 0 đến 15.

```text
scale     = (max − min) / 15
zp        = round(−min / scale)
mã        = round(x / scale) + zp        (giới hạn trong 0..15)
khôi phục = (mã − zp) × scale
```

Số 0 không còn cố định ở mã 0, nên phải lưu thêm **zero-point** để biết nó nằm ở mã nào.

### Ví dụ tính tay

Nén `[−1,2; −0,3; 0; 0,5; 2,1; 4,8]`

**Bước 1.** min = −1,2 và max = 4,8

**Bước 2.** scale = (4,8 + 1,2) / 15 = **0,4**

**Bước 3.** zp = 1,2 / 0,4 = **3**

**Bước 4.** Nén và khôi phục:

| Gốc | x / 0,4 | Làm tròn | Mã (cộng 3) | Khôi phục | Sai |
|---|---|---|---|---|---|
| −1,2 | −3 | −3 | **0** | −1,2 | 0 |
| −0,3 | −0,75 | −1 | **2** | −0,4 | 0,1 |
| 0 | 0 | 0 | **3** | 0 | 0 |
| 0,5 | 1,25 | 1 | **4** | 0,4 | 0,1 |
| 2,1 | 5,25 | 5 | **8** | 2,0 | 0,1 |
| 4,8 | 12 | 12 | **15** | 4,8 | 0 |

### Zero-point nằm ở đâu?

Tùy dữ liệu, nó có thể là bất kỳ mã nào từ 0 đến 15:

| Dữ liệu | min | max | zero-point |
|---|---|---|---|
| Toàn số không âm (sau ReLU) | 0 | 6 | 0 |
| Lệch về phía dương | −1,2 | 4,8 | 3 |
| Cân quanh 0 | −4,8 | 4,8 | 7 hoặc 8 |
| Toàn số không dương | −6 | 0 | 15 |

Đoạn min–max phải **luôn chứa số 0**. Nếu dữ liệu nằm từ 2 đến 5 thì lấy đoạn từ 0 đến 5.

### Vì sao zero-point phải là số nguyên?

Vì nó là một **mã**, và để **số 0 được khôi phục chính xác**. Số 0 xuất hiện rất nhiều trong mạng, ví dụ ở đầu ra ReLU và padding.

**Ví dụ:** min = −1,1 và max = 2,0 thì scale = 0,2067 và −min / scale = 5,32.

| Cách làm | Số 0 được khôi phục thành |
|---|---|
| Làm tròn zp = 5 | (5 − 5) × 0,2067 = **0** |
| Giữ zp = 5,32 | (5 − 5,32) × 0,2067 = **−0,066** |

Cái giá là thước bị dịch nhẹ: −1,1 được khôi phục thành −1,033.

> Đây là cách làm chuẩn. Một số phương pháp lưu zero-point dạng số thực, nhưng ít gặp hơn.

---

## 4. So sánh symmetric và asymmetric

### Nhìn trên cùng dữ liệu từ −1,2 đến 4,8

```text
                 không có dữ liệu      |<--------------- có dữ liệu --------------->|
Symmetric   |----|----|----|-----|----|----|----|----|----|----|-----|----|----|----|
Asymmetric                             |--|--|--|--|--|--|--|--|--|--|--|--|--|--|--|
          −4,8                       −1,2       0                                  4,8
```

Symmetric để phí nhiều vạch ở vùng không có dữ liệu. Asymmetric dồn cả 16 vạch vào vùng có dữ liệu, nên vạch mịn hơn: **0,4 so với 0,686**.

| Gốc | Symmetric | Sai | Asymmetric | Sai |
|---|---|---|---|---|
| −1,2 | −1,371 | 0,171 | −1,2 | **0** |
| −0,3 | 0 | 0,3 | −0,4 | **0,1** |
| 0,5 | 0,686 | 0,186 | 0,4 | **0,1** |
| 2,1 | 2,057 | **0,043** | 2,0 | 0,1 |
| 4,8 | 4,8 | 0 | 4,8 | 0 |

Asymmetric không thắng ở mọi số (xem 2,1), nhưng thắng tính chung.

### Bảng tổng hợp

| | Symmetric | Asymmetric |
|---|---|---|
| Lưu | scale | scale + zero-point |
| Số 0 nằm ở | Luôn là mã 0 | Mã bằng zero-point |
| Số vạch INT4 dùng | 15 | 16 |
| Tính toán | Đơn giản hơn | Thêm phép trừ zero-point |
| Dữ liệu lệch một phía | Lãng phí vạch | Tốt hơn hẳn |
| Thường dùng cho | Weights | Activation; đôi khi cả weights 4-bit |

### Kết quả đo

INT4 per-tensor, dữ liệu ngẫu nhiên:

| Dữ liệu | MSE symmetric | MSE asymmetric | Asymmetric tốt hơn |
|---|---|---|---|
| Weights, cân quanh 0 | 0,0369 | 0,0299 | khoảng 1,2 lần |
| Activation sau ReLU, toàn số ≥ 0 | 0,0165 | 0,0036 | **khoảng 4,6 lần** |

Với weights cân quanh 0, asymmetric vẫn nhỉnh hơn một chút vì dùng đủ 16 vạch, và vì min, max thật hiếm khi đối xứng hoàn toàn. Người ta vẫn hay chọn symmetric cho weights vì tính toán đơn giản hơn.

---

## 5. Per-tensor, per-channel, per-group

### Trước hết: hàng của ma trận W là gì?

Một tầng linear tính `y = W · x`. Ví dụ 3 đầu vào, 2 đầu ra:

```text
y₁ = w₁₁·x₁ + w₁₂·x₂ + w₁₃·x₃
y₂ = w₂₁·x₁ + w₂₂·x₂ + w₂₃·x₃

            x₁    x₂    x₃
W = y₁ → [ w₁₁   w₁₂   w₁₃ ]
    y₂ → [ w₂₁   w₂₂   w₂₃ ]
```

- **Mỗi hàng** tạo ra một đầu ra.
- Kích thước W = **số đầu ra × số đầu vào**, ở đây là 2 × 3.

### Ba cách chia

Mỗi khung `[ ]` dùng chung một scale:

```text
Per-tensor            Per-channel           Per-group

[ ■ ■ ■ ■ ■ ■ ■ ■     [ ■ ■ ■ ■ ■ ■ ■ ■ ]   [ ■ ■ ■ ■ ][ ■ ■ ■ ■ ]
  ■ ■ ■ ■ ■ ■ ■ ■     [ ■ ■ ■ ■ ■ ■ ■ ■ ]   [ ■ ■ ■ ■ ][ ■ ■ ■ ■ ]
  ■ ■ ■ ■ ■ ■ ■ ■ ]   [ ■ ■ ■ ■ ■ ■ ■ ■ ]   [ ■ ■ ■ ■ ][ ■ ■ ■ ■ ]

1 scale               3 scale               6 scale
```

Với ma trận 256 × 1.024:

| Cách chia | Bao nhiêu số chung một scale | Số scale |
|---|---|---|
| Per-tensor | 262.144 (cả ma trận) | 1 |
| Per-channel | 1.024 (một hàng) | 256 |
| Per-group 64 | 64 (một đoạn của hàng) | 4.096 |

---

## 6. Vì sao outlier phá hỏng cả ma trận

**Outlier** là một số lớn bất thường. Scale được tính từ số lớn nhất, nên một outlier kéo scale của **tất cả các số dùng chung với nó** lên theo.

### Ví dụ nhỏ tính tay được

Ma trận 2 × 8, có một outlier là **7,0**. Nén INT4 symmetric:

```text
Hàng 1:   0,1  −0,2   0,3   0,2  |   0,1  −0,3   0,2   7,0  ← outlier
Hàng 2:  −0,1   0,2  −0,3   0,1  |   0,3  −0,2   0,1   0,2
```

**Per-tensor:** scale = 7,0 / 7 = **1,0**. Mọi số nhỏ hơn nửa vạch (0,5) thành 0.

```text
Hàng 1:   0     0     0     0    |   0     0     0     7,0
Hàng 2:   0     0     0     0    |   0     0     0     0
```

**Per-channel:** hàng 1 có scale = 1,0 nên hỏng. Hàng 2 có scale riêng = 0,3 / 7 ≈ 0,043 nên vẫn tốt.

```text
Hàng 1:   0     0     0     0    |   0     0     0     7,0
Hàng 2:  −0,09  0,21 −0,30  0,09 |   0,30 −0,21  0,09  0,21
```

**Per-group (nhóm 4):** chỉ nhóm chứa outlier bị hỏng.

```text
Hàng 1:   0,09 −0,21  0,30  0,21 |   0     0     0     7,0
Hàng 2:  −0,09  0,21 −0,30  0,09 |   0,30 −0,21  0,09  0,21
```

| Cách chia | Số weights bình thường bị mất |
|---|---|
| Per-tensor | **15 / 15** |
| Per-channel | 7 / 15 |
| Per-group | **3 / 15** |

> Chia nhóm không loại bỏ outlier. Nó chỉ **khoanh vùng thiệt hại**.

### Đo trên ma trận lớn

Ma trận 256 × 1.024, weights có độ lệch chuẩn σ = 0,02, chèn **một** outlier bằng 1,0 (gấp 50 lần σ):

1. scale per-tensor = 1,0 / 7 ≈ 0,143
2. Nửa vạch ≈ 0,071, tức khoảng 3,6σ
3. Hơn 99,9% weights bình thường nhỏ hơn mức này, nên **gần như tất cả thành 0**

| INT4 symmetric | Sai số khi không có outlier | Sai số khi có 1 outlier | Weights bị ép về 0 |
|---|---|---|---|
| Per-tensor | 3,84% | **99,84%** | ≈ 100% |
| Per-channel | 2,08% | 2,45% | 20,1% |
| Per-group 64 | **1,17%** | **1,19%** | 14,9% |

*Sai số = MSE / phương sai của weights, tính trên các weights bình thường. 100% nghĩa là tệ ngang việc xóa hết weights về 0.*

### Asymmetric có cứu được không?

Gần như không. Per-tensor asymmetric với cùng outlier vẫn sai **80,2%**. Asymmetric giải quyết dữ liệu **lệch**, còn outlier cần được **chia nhóm**.

---

## 7. Vì sao 4-bit cần per-group

### Lý do 1: INT4 có quá ít vạch

Cùng ma trận và outlier ở trên, per-tensor symmetric:

| | INT8 | INT4 |
|---|---|---|
| Số vạch mỗi phía | 127 | **7** |
| scale | 0,008 | 0,143 |
| Weights nhỏ hơn mức này thành 0 | 0,2σ | **3,6σ** |
| Sai số | 1,3% | **99,8%** |

INT8 có nhiều vạch nên còn chịu được outlier. INT4 thì không còn dư địa.

### Lý do 2: nhóm nhỏ tốt hơn ngay cả khi không có outlier

Càng nhiều số thì càng dễ gặp một số lớn. Giống như người cao nhất trong một thành phố thường cao hơn người cao nhất trong một lớp học.

| Bao nhiêu số chung một scale | Số lớn nhất trung bình | Khoảng cách vạch INT4 |
|---|---|---|
| 64 (một nhóm) | 2,6σ | **0,37σ** |
| 1.024 (một hàng) | 3,4σ | 0,49σ |

Số lớn nhất nhỏ hơn → scale nhỏ hơn → vạch mịn hơn → sai số giảm từ 2,08% xuống 1,17%.

### Lý do 3: LLM có thể có nhiều outlier rải rác

Chèn 20 outlier vào 20 hàng khác nhau:

| INT4 symmetric | Sai số |
|---|---|
| Per-tensor | 99,8% |
| Per-channel | 9,8% |
| Per-group 64 | **1,7%** |

Per-channel mất cả 20 hàng, mỗi hàng 1.024 số. Per-group chỉ mất 20 nhóm, mỗi nhóm 64 số.

### Có đúng là "luôn phải" không?

**Gần đúng.** 4-bit per-channel vẫn tồn tại và chạy được, nhưng kém chính xác hơn. Nói **"4-bit gần như luôn dùng per-group"** sẽ chuẩn hơn.

---

## 8. Chi phí của per-group

### Dung lượng

Mỗi nhóm phải lưu một scale. Nếu scale là FP16 (16 bit):

```text
Bit mỗi tham số = 4 + 16 / kích thước nhóm
```

Asymmetric với zero-point 4 bit thì cộng thêm 4 / kích thước nhóm.

**Ví dụ:** các tầng linear của Llama-3.1-8B có 6.979.321.856 weights, ở 4-bit nặng 3,25 GiB.

```text
Nhóm 128:  6.979.321.856 / 128 = 54.525.952 scale
           54.525.952 × 2 byte = 109.051.904 byte
           109.051.904 / 1.048.576 = 104 MiB
```

| Cách chia | Dung lượng scale | Bit mỗi tham số | Thêm so với 4-bit | Sai số có 1 outlier |
|---|---|---|---|---|
| Per-channel | 2,6 MiB | 4,003 | 0,08% | 2,45% |
| Nhóm 256 | 52 MiB | 4,0625 | 1,6% | 1,70% |
| **Nhóm 128** | **104 MiB** | **4,125** | **3,1%** | **1,43%** |
| Nhóm 64 | 208 MiB | 4,25 | 6,3% | 1,19% |
| Nhóm 32 | 416 MiB | 4,5 | 12,5% | 0,96% |

*Cột sai số đo trên ma trận giả lập ở mục 6, không phải trên Llama.*

### Tốc độ và độ phức tạp

```text
Per-channel:  yᵢ = s × (q₁·x₁ + q₂·x₂ + ...)             nhân scale một lần
Per-group:    yᵢ = s₁ × (nhóm 1) + s₂ × (nhóm 2) + ...   nhân scale cho từng nhóm
```

Per-group phải đọc nhiều scale hơn và cần kernel phức tạp hơn. Mức chậm thực tế tùy kernel và phần cứng.

### Chọn nhóm bao nhiêu?

- Nhóm giảm một nửa thì **chi phí gấp đôi**, nhưng sai số chỉ giảm khoảng 16–19%.
- **32 đến 128** là khoảng phổ biến. GPTQ và AWQ thường dùng **128**.

---

## 9. Code tự kiểm chứng

Chạy được trên CPU, chỉ cần PyTorch:

```python
import torch

def fake_quant(x, bits=4, symmetric=True):
    """Nén rồi khôi phục. Mỗi hàng của x dùng một scale riêng."""
    if symmetric:
        lo, hi = -(2**(bits-1) - 1), 2**(bits-1) - 1          # INT4: -7..7
        scale = x.abs().amax(-1, keepdim=True) / hi
        zp = torch.zeros_like(scale)
    else:
        lo, hi = 0, 2**bits - 1                               # INT4: 0..15
        mn = x.amin(-1, keepdim=True).clamp(max=0)            # đoạn luôn chứa số 0
        mx = x.amax(-1, keepdim=True).clamp(min=0)
        scale = (mx - mn) / hi
        zp = torch.round(-mn / scale)
    q = torch.clamp(torch.round(x / scale) + zp, lo, hi)
    return (q - zp) * scale

# 1. Symmetric và asymmetric (mục 4)
x = torch.tensor([[-1.2, -0.3, 0.0, 0.5, 2.1, 4.8]])
print("symmetric ", [round(v, 3) for v in fake_quant(x, symmetric=True)[0].tolist()])
print("asymmetric", [round(v, 3) for v in fake_quant(x, symmetric=False)[0].tolist()])

# 2. Ba cách chia khi có outlier (mục 6)
W = torch.tensor([[ 0.1, -0.2,  0.3, 0.2, 0.1, -0.3, 0.2, 7.0],
                  [-0.1,  0.2, -0.3, 0.1, 0.3, -0.2, 0.1, 0.2]])
normal = W != 7.0
for name, shape in [("per-tensor", (1, -1)), ("per-channel", (2, -1)), ("per-group", (-1, 4))]:
    R = fake_quant(W.reshape(shape)).reshape(W.shape)
    lost = (R[normal] == 0).sum().item()
    mse = ((R - W)[normal]**2).mean().item()
    print(f"{name:12} mất {lost:2}/15 weights   MSE = {mse:.5f}")
```

Kết quả:

```text
symmetric  [-1.371, 0.0, 0.0, 0.686, 2.057, 4.8]
asymmetric [-1.2, -0.4, 0.0, 0.4, 2.0, 4.8]
per-tensor   mất 15/15 weights   MSE = 0.04333
per-channel  mất  7/15 weights   MSE = 0.02141
per-group    mất  3/15 weights   MSE = 0.00946
```

Đổi per-tensor, per-channel, per-group **chỉ cần `reshape`**. Công thức nén giữ nguyên.

---

## 10. Những chỗ dễ nhầm

| ❌ Nhầm | ✅ Đúng |
|---|---|
| Zero-point là một số thực dương mới | Nó là **mã** ứng với số thực 0 |
| Symmetric có 16 vạch | INT4 symmetric thường dùng **15** vạch, bỏ mã −8 |
| Asymmetric xử lý được outlier | Nó xử lý dữ liệu **lệch**; outlier cần **chia nhóm** |
| Per-group loại bỏ outlier | Nó chỉ **khoanh vùng** thiệt hại trong một nhóm |
| Per-group chỉ có ích khi có outlier | Nó tốt hơn **cả khi không có** outlier |
| Hai phần này loại trừ nhau | Chúng **độc lập**: có thể dùng symmetric hoặc asymmetric với bất kỳ cách chia nào |
| 4-bit bắt buộc per-group | **Gần như luôn**, không phải bắt buộc |

---

## 11. Trả lời phỏng vấn

**Symmetric và asymmetric khác nhau thế nào?**

> Symmetric đặt thước cân quanh 0 nên chỉ cần scale, đơn giản và hợp với weights. Asymmetric trải thước từ min đến max nên cần thêm zero-point, tức mã ứng với số thực 0. Nó hợp với dữ liệu lệch như activation sau ReLU.

**Vì sao 4-bit gần như luôn dùng per-group?**

> Scale do số lớn nhất quyết định. INT4 symmetric chỉ có 7 vạch mỗi phía, nên nếu cả ma trận chung một scale thì một outlier có thể ép gần hết weights về 0. Chia nhóm 32–128 số giúp outlier chỉ ảnh hưởng nhóm của nó, đổi lại tốn thêm khoảng 0,125–0,5 bit mỗi tham số để lưu scale.

**Nhớ nhanh trong 4 dòng**

1. Sai số tối đa là nửa vạch, nên cần giữ scale nhỏ.
2. Dữ liệu **lệch** → dùng asymmetric.
3. Có **outlier** → chia nhóm nhỏ.
4. Nhóm càng nhỏ thì càng chính xác, nhưng càng tốn chỗ lưu scale.

---

> Các số sai số được đo trên dữ liệu giả lập theo phân phối chuẩn, dùng để so sánh các cách nén với nhau. Mức sai số trên model thật sẽ khác.
