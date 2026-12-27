# RoPE Cheatsheet (Rotary Position Embedding)

> **Một câu:** RoPE đưa vị trí vào attention bằng cách **xoay** vector Query và Key một góc tỉ lệ với vị trí của token. Nhờ vậy tích vô hướng `q · k` chỉ phụ thuộc vào nội dung hai token và **khoảng cách** giữa chúng.

## 1. Vì sao cần RoPE?

Self-attention không tự biết thứ tự. Nếu không có thông tin vị trí (và không có mask), "chó cắn người" và "người cắn chó" chỉ là cùng một tập token.

| Cách làm | Đưa vị trí vào đâu | Hạn chế chính |
|---|---|---|
| Sinusoidal (Transformer gốc) | Cộng vào embedding đầu vào | Vị trí trộn lẫn với nội dung, quan hệ tương đối chỉ là gián tiếp |
| Learned absolute (GPT-2, BERT) | Cộng vào embedding đầu vào | Không có vector cho vị trí vượt quá độ dài đã train |
| Relative bias (T5), ALiBi | Cộng bias vào attention score | Bias không phụ thuộc nội dung của q và k |
| **RoPE** (LLaMA, Qwen, Mistral...) | **Xoay q và k ở mỗi layer** | Vượt xa độ dài đã train thì vẫn giảm chất lượng (xem mục 7) |

## 2. Trực giác: kim đồng hồ

1. Chia vector `d` chiều thành `d/2` cặp. Mỗi cặp là một mũi tên trên mặt phẳng 2D.
2. Token ở vị trí `m` thì xoay mũi tên đi một góc `m·θ`.
3. Mỗi cặp có tốc độ xoay `θ` riêng, giống kim giây, kim phút và kim giờ.

Khi so hai token ở vị trí `m` và `n`, phần xoay chung triệt tiêu, chỉ còn góc lệch `(m − n)·θ`. Dời cả câu đi 100 vị trí thì góc lệch vẫn y nguyên.

## 3. Công thức

**Tần số** của cặp thứ `i`, với `d` là số chiều của **một head** và `base` thường là 10000:

```text
θ_i = base^(−2i/d)        với i = 0, 1, ..., d/2 − 1
```

**Phép xoay** cặp `(x1, x2)` tại vị trí `m`:

```text
x1' = x1·cos(m·θ_i) − x2·sin(m·θ_i)
x2' = x1·sin(m·θ_i) + x2·cos(m·θ_i)
```

Viết gọn là `x' = R(m·θ_i) · x`, với `R(α)` là ma trận xoay góc `α`:

```text
R(α) = [ cos α   −sin α ]
       [ sin α    cos α ]
```

**Dạng số phức** (tương đương, gọn hơn): đặt `z = x1 + j·x2`, với `j` là đơn vị ảo:

```text
z' = z · e^(j·m·θ_i)
```

**Vì sao ra vị trí tương đối?** Ma trận xoay có tính chất `R(α)ᵀ · R(β) = R(β − α)`, nên:

```text
(R(mθ)·q)ᵀ · (R(nθ)·k)  =  qᵀ · R((n − m)·θ) · k
```

Khai triển cho một cặp, với `Δ = m − n`:

```text
score = (q1·k1 + q2·k2)·cos(Δ·θ) + (q1·k2 − q2·k1)·sin(Δ·θ)
```

`m` và `n` không còn đứng riêng, chỉ còn `Δ`. Score của cả head là tổng trên `d/2` cặp.

## 4. Ví dụ tính tay

Lấy `d = 2`, `θ = 1`, `q = k = (1, 0)`. Khi đó score = cos(m − n).

| Vị trí q | Vị trí k | Khoảng cách | Score |
|---:|---:|---:|---:|
| 1 | 1 | 0 | 1.000 |
| 2 | 1 | 1 | 0.540 |
| 3 | 1 | 2 | −0.416 |
| 103 | 101 | 2 | −0.416 |

Hai dòng cuối bằng nhau dù vị trí tuyệt đối khác hẳn.

## 5. Vì sao cần nhiều tần số?

Chỉ một tần số thì cứ xoay hết vòng là lặp lại, không phân biệt được khoảng cách 0 với một chu kỳ. Ví dụ với `d = 64`, `base = 10000`:

| Cặp `i` | θ | Chu kỳ 2π/θ (token) | Vai trò |
|---:|---:|---:|---|
| 0 | 1 | ~6.3 | "Kim giây": phân biệt các token sát nhau |
| 16 | 0.01 | ~628 | "Kim phút": cỡ đoạn văn |
| 31 | ~0.000133 | ~47,117 | "Kim giờ": gần như đứng yên, phân biệt khoảng cách xa |

**Tăng `base`** thì các cặp (trừ cặp 0) xoay chậm lại, chu kỳ dài ra, hợp với context dài hơn. Ví dụ: LLaMA 2 dùng 10,000, LLaMA 3 dùng 500,000, Qwen2.5 dùng 1,000,000.

## 6. Code PyTorch

```python
import torch

def build_rope(head_dim, positions, base=10000.0):
    """positions: (T,) -> cos, sin: (T, head_dim)"""
    assert head_dim % 2 == 0
    i = torch.arange(0, head_dim, 2).float()
    inv_freq = base ** (-i / head_dim)                  # (d/2,)
    angles = torch.outer(positions.float(), inv_freq)   # (T, d/2)
    angles = torch.cat([angles, angles], dim=-1)        # (T, d)
    return angles.cos(), angles.sin()

def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)

def apply_rope(x, cos, sin):
    """x: (batch, heads, T, head_dim)"""
    return x * cos + rotate_half(x) * sin
```

Đặt vào attention: xoay **sau** khi chiếu và tách head, **trước** khi nhân `q @ k`:

```python
def attention(q, k, v, positions, base=10000.0):
    """q, k, v: (batch, heads, T, head_dim), đã chiếu và tách head"""
    cos, sin = build_rope(q.shape[-1], positions, base)
    q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)   # KHÔNG xoay v
    return torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
```

Kiểm tra nhanh hai tính chất quan trọng nhất:

```python
q, k, v = (torch.randn(1, 4, 10, 64) for _ in range(3))
pos = torch.arange(10)

# 1. Dời mọi vị trí đi 100 -> kết quả không đổi
a, b = attention(q, k, v, pos), attention(q, k, v, pos + 100)
assert torch.allclose(a, b, atol=1e-4)

# 2. Xoay không làm đổi độ dài vector
q_rot = apply_rope(q, *build_rope(64, pos))
assert torch.allclose(q.norm(dim=-1), q_rot.norm(dim=-1), atol=1e-4)
```

## 7. Kéo dài context (RoPE scaling)

Model train tới 8K mà chạy ở 32K sẽ gặp các góc xoay chưa từng thấy. Gọi `s` là tỉ lệ context mới / context cũ (ở đây `s = 4`):

| Phương pháp | Ý tưởng | Ghi chú |
|---|---|---|
| **Linear / Position Interpolation** | Chia vị trí cho `s`: `m → m/s` | Đơn giản, nhưng các token sát nhau khó phân biệt hơn, thường cần fine-tune ngắn |
| **NTK-aware** | Tăng base: `base' = base · s^(d/(d−2))` | Gần như giữ nguyên tần số cao, có thể dùng không cần fine-tune |
| **Dynamic NTK** | Như trên, nhưng `s` tăng theo độ dài thực tế | Chuỗi ngắn không bị ảnh hưởng |
| **YaRN** | Giữ tần số cao, nén tần số thấp, chuyển tiếp dần ở giữa, kèm chỉnh nhiệt độ attention | Thường tốt hơn Linear, cần fine-tune ít |
| **LongRoPE** | Tìm hệ số scale riêng cho từng cặp chiều | Nhắm tới context rất dài |

Scale được context **không** có nghĩa là model dùng tốt thông tin ở xa. Hãy đo trên tác vụ thật.

## 8. Ưu và nhược điểm

**Ưu**
- Không thêm tham số cần học.
- Có vị trí tương đối mà không cần ma trận bias `T × T`.
- Giữ nguyên độ dài vector q và k.
- Dùng được với KV cache và các kernel attention nhanh như FlashAttention, vì chỉ sửa q, k trước khi nhân.

**Nhược**
- Không tự ngoại suy tốt ra ngoài độ dài đã train.
- `head_dim` phải chẵn.
- Phải xoay lại ở mọi layer (chi phí nhỏ).
- Score không giảm đều theo khoảng cách: từng cặp dao động theo cos/sin, mô hình tự học cách dùng.

## 9. Lỗi hay gặp

| Lỗi | Cách đúng |
|---|---|
| Xoay cả `v` | Chỉ xoay `q` và `k` |
| Cộng RoPE vào embedding đầu vào | RoPE là phép **xoay** bên trong attention, ở mỗi layer |
| Dùng `d_model` để tính tần số | Dùng `head_dim = d_model / n_heads` (hoặc giá trị riêng trong config) |
| Khi sinh từng token có KV cache, vị trí luôn bằng 0 | Token mới có vị trí = số token đã có trong cache |
| Xoay lại `k` lấy từ cache | `k` thường được lưu **sau khi** đã xoay, chỉ xoay `k` mới |
| Tính góc bằng fp16 | Tính góc bằng float32 rồi mới ép kiểu cos/sin |
| Nạp weight nhưng sai cách ghép cặp | Xem bên dưới |

**Hai cách ghép cặp** cho cùng một ý tưởng nhưng **không** thay thế nhau được khi dùng chung weight:

- *Interleaved* (paper gốc, code LLaMA của Meta): ghép `(x0, x1), (x2, x3), ...`
- *Half-split* (Hugging Face, code ở mục 6): ghép `(x0, x_{d/2}), (x1, x_{d/2+1}), ...`

Vì vậy script chuyển weight LLaMA từ Meta sang Hugging Face phải hoán vị lại `q_proj` và `k_proj`.

## 10. Tóm tắt để nhớ

- **Xoay gì?** `q` và `k`, không xoay `v`.
- **Xoay bao nhiêu?** `vị trí × θ_i`, với `θ_i = base^(−2i/d)`.
- **Được gì?** Score phụ thuộc vào `m − n`, không phụ thuộc vị trí tuyệt đối.
- **Nhiều tần số để làm gì?** Cặp nhanh lo gần, cặp chậm lo xa.
- **Muốn context dài hơn?** Tăng `base` khi train, hoặc dùng NTK / YaRN cho model có sẵn.

## Đọc thêm

- RoPE: Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding* (arXiv 2104.09864)
- Position Interpolation: Chen et al., *Extending Context Window of Large Language Models via Positional Interpolation* (arXiv 2306.15595)
- YaRN: Peng et al., *YaRN: Efficient Context Window Extension of Large Language Models* (arXiv 2309.00071)
- LongRoPE: Ding et al., *LongRoPE: Extending LLM Context Window Beyond 2 Million Tokens* (arXiv 2402.13753)
