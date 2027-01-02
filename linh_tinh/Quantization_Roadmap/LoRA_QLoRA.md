**LoRA (Low-Rank Adaptation) là cách fine-tune mô hình lớn mà không sửa trọng số gốc.** Ta đóng băng toàn bộ mô hình, gắn thêm vài ma trận rất nhỏ bên cạnh và chỉ train các ma trận đó.

Bạn có thể hình dung mô hình gốc là một cuốn sách giáo khoa dày. Full fine-tuning là in lại cả cuốn. LoRA là giữ nguyên sách và dán thêm giấy ghi chú.

## 1. LoRA giải quyết vấn đề gì?

Lấy mô hình 7 tỷ tham số, lưu ở 16-bit (2 byte mỗi số). Full fine-tuning bằng Adam cần khoảng:

| Thứ phải chứa trong GPU | Full fine-tuning | LoRA |
|---|---|---|
| Trọng số mô hình | 14 GB | 14 GB |
| Gradient | 14 GB | vài chục MB |
| 2 bộ trạng thái của Adam | 28 GB | vài chục MB |
| Tổng (chưa tính activation) | ~56 GB | ~14 GB |

Gradient và Adam chỉ cần cho những tham số được train. Train ít tham số thì hai khoản này gần như biến mất. Ngoài ra, mỗi bản full fine-tune là một file 14 GB, còn một adapter LoRA thường chỉ vài MB đến vài trăm MB.

## 2. Ý tưởng cốt lõi

Fine-tuning biến trọng số `W` thành `W + ΔW`, với `ΔW` là phần thay đổi. LoRA không học trực tiếp `ΔW` mà viết nó thành tích của hai ma trận nhỏ:

```
ΔW = B × A
W: 4096 × 4096  → 16.777.216 số
A:    8 × 4096  →     32.768 số
B: 4096 × 8     →     32.768 số
A + B           →     65.536 số  (≈ 0,39% của W)
```

Số 8 ở đây là rank `r`, do bạn chọn.

**"Hạng thấp" nghĩa là gì?** Trong hình thứ hai, khi r = 1, mọi hàng của ΔW có cùng một hoa văn, chỉ khác độ đậm nhạt hoặc đảo dấu. Ma trận có 256 ô nhưng thực ra chỉ chứa 32 số thông tin. Tăng r thì hoa văn phức tạp dần. Rank chính là số "kiểu thay đổi" độc lập mà ΔW chứa được.

**Vì sao ít vậy mà vẫn đủ?** Mô hình gốc đã biết ngôn ngữ và kiến thức chung. Fine-tuning thường chỉ chỉnh hướng một chút, như đổi giọng văn hay định dạng đầu ra. LoRA giả định thay đổi đó nằm trong ít chiều. Giả định này thường đúng trong thực nghiệm, nhưng không phải luôn luôn.

## 3. Công thức và ví dụ tính tay

```
h = W·x + (α/r) · B·(A·x)
```

Thử với `x = [1, 2, 3, 4]`, r = 1, α/r = 1:

```
A = [1, 0, 2, 0]        B = [0.5, 0, -1, 0]ᵀ

Bước 1, nén:      A·x = 1×1 + 0×2 + 2×3 + 0×4 = 7
Bước 2, bung ra:  B·7 = [3.5, 0, -7, 0]
Bước 3, cộng:     h = W·x + [3.5, 0, -7, 0]
```

Bốn số được nén thành một số, rồi bung lại thành bốn. A quyết định cần chú ý gì trong đầu vào, còn B quyết định sửa đầu ra thế nào.

## 4. Quá trình train

1. **Khởi tạo:** A ngẫu nhiên, B toàn số 0. Vì vậy B·A = 0, và lúc bắt đầu mô hình chạy y hệt bản gốc.
2. **Forward:** tính `h` theo công thức trên, rồi tính loss.
3. **Backward:** gradient vẫn truyền xuyên qua W, nhưng chỉ A và B được cập nhật.
4. **Lặp lại** cho đến khi loss trên tập validation ngừng giảm.

Không thể cho cả A và B bằng 0. Gradient của B phụ thuộc vào A và ngược lại, nên cả hai sẽ mãi bằng 0 và không học được gì.

## 5. Sau khi train

- **Gộp vào mô hình:** tính `W_mới = W + (α/r)·B·A`. Kích thước không đổi, nên khi chạy không chậm hơn bản gốc.
- **Để riêng:** giữ một mô hình gốc và đổi adapter theo tác vụ, chẳng hạn một adapter tóm tắt và một adapter phân loại. Cách này linh hoạt nhưng tốn thêm chút tính toán.

## 6. Các tham số cần chọn

| Tham số | Ý nghĩa | Điểm bắt đầu |
|---|---|---|
| `r` | Sức chứa của adapter | 8 hoặc 16 |
| `lora_alpha` | Độ mạnh của phần LoRA (nhân α/r) | bằng r hoặc 2r |
| `target_modules` | Gắn vào lớp nào | `q_proj`, `v_proj`; cần mạnh hơn thì thêm các lớp khác |
| `lora_dropout` | Giảm overfitting | 0,05 |
| `learning_rate` | Tốc độ học | 1e-4 đến 2e-4 |

Nếu mô hình học chưa tới, hãy thử gắn vào nhiều lớp hơn hoặc tăng r. Nếu overfit, hãy giảm r, giảm số epoch hoặc thêm dữ liệu.

## 7. Code với thư viện PEFT

```python
from transformers import AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

model = AutoModelForCausalLM.from_pretrained("ten-mo-hinh-goc")

config = LoraConfig(
    r=8,
    lora_alpha=16,                        # hệ số nhân = 16/8 = 2
    target_modules=["q_proj", "v_proj"],  # tên lớp tùy mô hình
    lora_dropout=0.05,
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, config)
model.print_trainable_parameters()

# ... train như bình thường ...

model.save_pretrained("adapter")          # chỉ lưu A và B
merged = model.merge_and_unload()         # hoặc gộp vào W
```

Với mô hình 32 lớp, mỗi lớp gắn vào 2 ma trận 4096 × 4096, tổng số tham số train là 32 × 2 × 65.536 ≈ 4,2 triệu, tức khoảng 0,06% của 7 tỷ.

## 8. QLoRA

QLoRA là LoRA cộng với việc nén mô hình gốc xuống 4-bit. Phần trọng số giảm từ 14 GB còn khoảng 4 GB, nên mô hình 7B có thể train trên một GPU phổ thông. A và B vẫn được giữ ở độ chính xác cao hơn. Đổi lại, train thường chậm hơn và chất lượng có thể giảm nhẹ.

## 9. Khi nào nên dùng?

- **Hợp:** dạy phong cách, định dạng đầu ra, phân loại hoặc một tác vụ hẹp.
- **Kém hợp:** dạy lượng lớn kiến thức mới hoặc một ngôn ngữ mô hình gần như chưa biết. Lúc này full fine-tuning thường tốt hơn.
- **Nên dùng RAG:** khi cần tra cứu dữ kiện chính xác hoặc hay thay đổi. LoRA không đảm bảo mô hình nhớ đúng từng con số.

## Đọc thêm

- Hu và cộng sự (2021), *LoRA: Low-Rank Adaptation of Large Language Models*
- Dettmers và cộng sự (2023), *QLoRA: Efficient Finetuning of Quantized LLMs*

