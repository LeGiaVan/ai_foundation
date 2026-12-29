# AWQ: Câu hỏi tự luận và đáp án mẫu

> **AWQ** (*Activation-aware Weight Quantization*) là cách nén weights xuống 4-bit sau khi train (PTQ). Ý tưởng chính: **bảo vệ những weights quan trọng, và nhìn vào activation để biết weights nào quan trọng.**

## Mục lục

**Phần A: Lý thuyết**

1. [Weights và activation](#câu-1-weights-và-activation)
2. [Cùng sai số, khác ảnh hưởng](#câu-2-cùng-sai-số-khác-ảnh-hưởng)
3. [Mẹo nhân s](#câu-3-mẹo-nhân-s)
4. [Vì sao dùng công thức với α](#câu-4-vì-sao-dùng-công-thức-với-α)
5. [So sánh với các cách nén khác](#câu-5-so-sánh-với-các-cách-nén-khác)

**Phần B: Ứng dụng**

6. [Model 3B trên GPU 4 GB](#câu-6-model-3b-trên-gpu-4-gb)
7. [Dữ liệu mẫu khác ngôn ngữ](#câu-7-dữ-liệu-mẫu-khác-ngôn-ngữ)
8. [AWQ có đủ để phục vụ nhiều người?](#câu-8-awq-có-đủ-để-phục-vụ-nhiều-người)
9. [Scale theo cột, chia nhóm theo hàng](#câu-9-scale-theo-cột-chia-nhóm-theo-hàng)

---

# Phần A: Lý thuyết

## Câu 1: Weights và activation

### Câu hỏi

Giải thích sự khác nhau giữa weights và activation trong một tầng linear. Vì sao AWQ chỉ nén weights mà không nén activation?

### Trả lời

Trong một tầng linear **y = W · x**:

| | Weights (W) | Activation (x) |
|---|---|---|
| Là gì | Tham số model học được khi train | Giá trị sinh ra khi model chạy |
| Nằm ở đâu | Trong file model | Chỉ tồn tại tạm trong lúc tính |
| Thay đổi? | Cố định sau khi train | Mỗi câu hỏi, mỗi token một khác |

Activation là dữ liệu chạy qua mạng: **đầu ra của lớp trước là đầu vào của lớp sau**. Chỉ weights mới gọi là "tham số" (parameters).

**Ví dụ:** khi tính tiền ở quán nước, giá trên menu giống weights (cố định, ai cũng như nhau), còn số ly khách gọi giống activation (mỗi khách một khác).

**Vì sao AWQ chỉ nén weights:**

- **Weights cố định**, nên chỉ cần nén một lần rồi dùng mãi.
- **Activation đổi theo từng đầu vào**, nên nếu nén thì phải nén lại mỗi lần chạy.
- Activation thường có **nhiều outlier**, nên rất khó nén xuống 4-bit mà không mất chất lượng.

Vì vậy AWQ thuộc kiểu **W4A16**: weights 4-bit, activation vẫn 16-bit.

---

## Câu 2: Cùng sai số, khác ảnh hưởng

### Câu hỏi

Hai weights có cùng độ lớn và bị làm tròn với cùng một sai số. Vì sao chúng có thể gây ra mức sai lệch khác nhau ở đầu ra của tầng? Cho một ví dụ bằng số.

### Trả lời

Mỗi weight được **nhân với activation** của kênh tương ứng trước khi cộng vào đầu ra. Vì vậy, sai số của weight cũng bị nhân với activation:

```text
Sai lệch ở đầu ra = Sai số của weight × Activation
```

**Ví dụ:** tầng có hai đầu vào, `y = w₁ × x₁ + w₂ × x₂`. Qua nhiều câu mẫu, x₁ thường cỡ 30 còn x₂ chỉ cỡ 10. Cả w₁ và w₂ đều bị làm tròn sai 0,01:

| Weight | Sai số weight | Activation | Sai lệch ở đầu ra |
|---|---|---|---|
| w₁ | 0,01 | 30 | **0,3** |
| w₂ | 0,01 | 10 | 0,1 |

Cùng một sai số, nhưng w₁ gây hại gấp 3 lần. Weight đi với **activation lớn** là weight **quan trọng**, dù độ lớn của chính nó không khác gì weight kia.

---

## Câu 3: Mẹo nhân s

### Câu hỏi

Trình bày mẹo nhân `s` của AWQ. Bài làm cần có:

- Đẳng thức toán học giải thích vì sao kết quả không đổi
- Lý do sai số làm tròn của weight được scale giảm khoảng `s` lần
- Khi nào lập luận đó không còn đúng nữa

### Trả lời

**1. Đẳng thức**

```text
w × x = (w × s) × (x / s)          ← đúng tuyệt đối
Q(w × s) × (x / s)                 ← AWQ thực sự tính, chỉ lệch do làm tròn Q
```

Nhân weight với `s` và chia activation cho `s` thì về lý thuyết kết quả không đổi. Sai lệch chỉ đến từ phép làm tròn `Q`.

**2. Vì sao sai số giảm khoảng s lần**

1. Làm tròn về vạch gần nhất luôn sai tối đa **nửa vạch**, tức Δ/2.
2. Khoảng cách vạch Δ do **số lớn nhất của nhóm** quyết định. Nhân một weight không phải lớn nhất với `s` thường không làm đổi số lớn nhất, nên Δ **gần như giữ nguyên**.
3. Sau khi làm tròn, kết quả được chia lại cho `s`, nên sai số chỉ còn tối đa **Δ / (2s)**.

**Ví dụ:** nhóm INT4 symmetric có số lớn nhất 0,80, nên Δ = 0,80 / 7 ≈ 0,114. Weight quan trọng là 0,05.

| | Trước khi nén | Làm tròn | Chia lại s | Sai |
|---|---|---|---|---|
| Không scale | 0,05 | 0 | 0 | **0,05** (mất hẳn) |
| s = 2 | 0,10 | 0,114 | 0,057 | **0,007** |

**3. Khi nào không còn đúng**

Khi `s` quá lớn, weight được scale **vượt số lớn nhất của nhóm**. Lúc này nó quyết định Δ, nên Δ giãn ra và **mọi weight khác trong nhóm bị thô đi**. Weight được scale tự biến thành một outlier.

---

## Câu 4: Vì sao dùng công thức với α

### Câu hỏi

Vì sao AWQ không chọn `s` riêng cho từng kênh một cách tự do, mà dùng công thức `s = (độ lớn activation)^α` với một α chung? Nếu chọn α quá nhỏ hoặc quá lớn thì điều gì xảy ra?

### Trả lời

**Lưu ý:** mỗi kênh **vẫn có `s` riêng**, vì độ lớn activation của mỗi kênh khác nhau. Thứ dùng chung chỉ là **α**:

```text
s₁ = (activation trung bình kênh 1)^α
s₂ = (activation trung bình kênh 2)^α      ← cùng α, nhưng s khác nhau
```

**Vì sao không chọn từng s tự do:**

- **Quá nhiều số cần tìm:** một tầng có hàng nghìn kênh, tìm từng `s` rất tốn kém.
- **Dễ khớp quá mức với dữ liệu mẫu:** tối ưu hàng nghìn số trên khoảng 128 mẫu thì `s` dễ chỉ tốt với dữ liệu mẫu, chạy dữ liệu thật thì kém.
- **Tìm α rất rẻ:** chỉ cần thử khoảng 20 giá trị từ 0 đến 1, mỗi lần nén thử rồi đo sai số đầu ra.

**Ảnh hưởng của α** (mô phỏng trên một tầng 1.024 × 1.024, 1% kênh có activation lớn gấp 20 lần):

| α | s | Sai số đầu ra |
|---|---|---|
| 0 | Mọi s = 1, tức nén thường | 1,41% |
| **0,3** | **Scale vừa phải** | **0,55% (tốt nhất)** |
| 0,5 | Scale mạnh hơn | 0,94% |
| 1 | Scale đúng bằng độ lớn activation | 8,58% |

- **α quá nhỏ:** `s` gần 1, weights quan trọng gần như không được bảo vệ.
- **α quá lớn:** weights quan trọng thành số lớn nhất nhóm, làm **các weight khác** bị thô đi. Kết quả có thể tệ hơn cả không scale.

---

## Câu 5: So sánh với các cách nén khác

### Câu hỏi

So sánh AWQ với ba cách: làm tròn thường, NF4 của bitsandbytes và GPTQ. Mỗi cách cần nêu cách xử lý weights quan trọng, có cần dữ liệu mẫu không, và mức phụ thuộc vào dữ liệu mẫu. Cuối bài, giải thích vì sao AWQ thường ít bị ảnh hưởng hơn GPTQ khi dữ liệu mẫu khác với dữ liệu thật.

### Trả lời

| | Làm tròn thường | NF4 | GPTQ | AWQ |
|---|---|---|---|---|
| Xử lý weights quan trọng | Không phân biệt | Không phân biệt; chỉ có vạch dày ở gần 0 cho mọi nhóm | Nén từng cột, rồi sửa các weight chưa nén để bù sai số | Nhân `s` cho các kênh có activation lớn |
| Cần dữ liệu mẫu? | Không | Không | Có | Có |
| Phụ thuộc dữ liệu mẫu | Không | Không | Nhiều hơn | Ít hơn |

**Ghi chú:**

- **NF4** cho weights nhỏ độ mịn cao hơn, nhưng **weight nhỏ chưa chắc là weight quan trọng**. NF4 không nhìn vào activation.
- **GPTQ** dựa vào **tương quan giữa các kênh activation** trong dữ liệu mẫu để quyết định nên sửa các weight còn lại thế nào.

**Vì sao AWQ ít phụ thuộc dữ liệu mẫu hơn GPTQ:**

- GPTQ **điều chỉnh từng giá trị weight** dựa trên tương quan chi tiết của activation trong dữ liệu mẫu. Nó có rất nhiều "bậc tự do" để khớp với dữ liệu đó, nên dễ khớp quá mức.
- AWQ chỉ dùng **độ lớn trung bình** của mỗi kênh cộng với một α. Nó không tối ưu từng weight, nên ít khớp quá mức và chịu được dữ liệu thật khác dữ liệu mẫu tốt hơn.

---

# Phần B: Ứng dụng

## Câu 6: Model 3B trên GPU 4 GB

### Câu hỏi

Bạn có GPU 4 GB và muốn chạy một model 3B để thử nghiệm chatbot. Hãy so sánh ba lựa chọn: BF16, NF4 và AWQ 4-bit. Với mỗi lựa chọn, ước lượng VRAM cho weights và nêu nó có vừa không. Cuối cùng chọn một lựa chọn và giải thích lý do.

### Trả lời

Lấy ví dụ Qwen2.5-3B (khoảng 3,09 tỷ tham số):

| Cách | Weights | Vừa 4 GB? |
|---|---|---|
| BF16 | 3,09 × 2 ≈ **6,2 GB** | Không |
| NF4 | ≈ **2,05 GB** | Có |
| AWQ 4-bit, nhóm 128 | ≈ **2,1 GB** | Có |

Cách ước lượng AWQ:

- Các lớp linear: khoảng 2,77 tỷ tham số × 4,25 bit (4 bit + scale mỗi nhóm) ≈ 1,47 GB
- Embedding vẫn ở 16-bit: khoảng 0,62 GB

Cộng thêm KV cache khoảng 0,15 GB (4K token) và overhead khoảng 0,6 GB, tổng **khoảng 2,8–3 GB, vừa 4 GB**.

**Lựa chọn:**

- **AWQ để chạy chatbot:** chất lượng 4-bit thường tốt, kernel chạy nhanh, và có sẵn bản `-AWQ` trên Hugging Face. Lưu ý: vLLM trên Windows cần chạy qua WSL.
- **NF4 nếu muốn fine-tune** bằng QLoRA.

---

## Câu 7: Dữ liệu mẫu khác ngôn ngữ

### Câu hỏi

Bạn tự nén một model bằng AWQ, dùng dữ liệu mẫu hoàn toàn là tiếng Anh, nhưng chatbot của bạn trả lời bằng tiếng Việt. Hãy dự đoán vấn đề có thể xảy ra, giải thích vì sao vấn đề đó có thể nhẹ hơn so với GPTQ, và đề xuất cách kiểm tra và khắc phục.

### Trả lời

**Vấn đề có thể xảy ra:** độ lớn activation đo trên tiếng Anh có thể khác khi model xử lý tiếng Việt. Một số kênh quan trọng với tiếng Việt có thể không được bảo vệ, khiến chất lượng tiếng Việt giảm nhiều hơn tiếng Anh.

**Vì sao nhẹ hơn GPTQ:**

- AWQ chỉ dùng độ lớn trung bình của từng kênh.
- Các kênh có activation lớn thường lớn **ở hầu hết mọi đầu vào**, không riêng một ngôn ngữ, nên phần lớn vẫn được bảo vệ đúng.
- GPTQ khớp chi tiết với tương quan trong dữ liệu mẫu, nên dễ bị lệch hơn khi ngôn ngữ thay đổi.

**Cách kiểm tra:**

1. Chạy cùng một bộ câu hỏi tiếng Việt trên bản BF16 và bản AWQ, so sánh tỉ lệ trả lời đúng.
2. Đo perplexity của hai bản trên văn bản tiếng Việt.

**Cách khắc phục:**

- Nén lại với dữ liệu mẫu tiếng Việt, tốt nhất là câu hỏi thật của chatbot
- Hoặc trộn cả tiếng Anh lẫn tiếng Việt trong dữ liệu mẫu
- Nếu vẫn kém, chuyển sang 8-bit

---

## Câu 8: AWQ có đủ để phục vụ nhiều người?

### Câu hỏi

Một đồng nghiệp đề xuất: "Muốn phục vụ nhiều người dùng hơn trên cùng GPU, ta chỉ cần chuyển model từ BF16 sang AWQ là đủ." Bạn đồng ý đến đâu và không đồng ý ở đâu? Hãy nêu phần nào của VRAM AWQ giúp giảm, phần nào không; tính ví dụ cho Llama 8B, 10 người dùng, mỗi người 8K token (KV cache 128 KiB mỗi token); và đề xuất thêm ít nhất một cách khác.

### Trả lời

**Đồng ý một phần:** AWQ giảm mạnh dung lượng weights, giải phóng VRAM cho KV cache, nên phục vụ được nhiều người hơn.

**Không đồng ý:** AWQ **không làm giảm KV cache** của mỗi người. Mỗi người thêm vào vẫn tốn đúng như trước.

**Ví dụ với Llama 8B, 10 người, mỗi người 8K token:**

| | BF16 | AWQ |
|---|---|---|
| Weights | 16 GB | ≈ 5,8 GB |
| KV cache: 10 × 8.192 × 128 KiB | 10 GiB ≈ 10,7 GB | **10,7 GB (không đổi)** |
| Overhead | ≈ 1 GB | ≈ 1 GB |
| **Tổng** | **≈ 27,7 GB** | **≈ 17,5 GB** |

Trên GPU 24 GB, mỗi người tốn khoảng 1,07 GB KV cache:

- **BF16:** còn 24 − 16 − 1 = 7 GB → khoảng **6 người**
- **AWQ:** còn 24 − 5,8 − 1 = 17,2 GB → khoảng **16 người**

**Cách khác để phục vụ nhiều người hơn:**

- **Nén KV cache** xuống FP8, giảm khoảng một nửa
- Dùng **vLLM** (PagedAttention) để không lãng phí bộ nhớ cấp phát trước
- **Giới hạn độ dài context**, ví dụ 4K thay vì 8K
- Chọn model có **ít KV head** hơn

**Lưu ý thêm:** khi có rất nhiều người cùng lúc, việc giải nén weights 4-bit có thể khiến AWQ **không nhanh hơn** BF16. Lợi ích chính của AWQ là tiết kiệm VRAM.

---

## Câu 9: Scale theo cột, chia nhóm theo hàng

### Câu hỏi

AWQ nhân cả **cột** weights với `s`, nhưng các nhóm 128 số thường được chia **theo hàng** (128 số liền nhau trong cùng một hàng). Như vậy, một cột được scale sẽ nằm rải rác ở nhiều nhóm khác nhau.

- Điều này có làm mẹo của AWQ mất tác dụng không? Vì sao?
- Nếu trong một hàng có nhiều cột được scale mạnh và rơi vào cùng một nhóm thì có rủi ro gì?
- Bước tìm α giúp hạn chế rủi ro đó như thế nào?

### Trả lời

**Vì sao scale theo cột:** mỗi đầu ra là `yᵢ = Σ wᵢⱼ × xⱼ`, nên activation xⱼ luôn được nhân với cột j. Muốn chia xⱼ cho `sⱼ` thì phải nhân **cả cột j** với `sⱼ`.

```text
       x₁    x₂    x₃
W = [ w₁₁   w₁₂   w₁₃ ]   ← nhóm theo hàng
    [ w₂₁   w₂₂   w₂₃ ]   ← nhóm theo hàng
      ×s₁   ×s₂   ×s₃     ← scale theo cột
```

**1. Mẹo không mất tác dụng**

Mỗi phần tử của cột j nằm trong nhóm của hàng mình. Trong từng nhóm, nếu weight đã scale chưa vượt số lớn nhất của nhóm thì Δ giữ nguyên, và sai số của weight đó vẫn giảm `s` lần. Tác dụng xảy ra **trong từng nhóm riêng**, nên không cần cả cột nằm chung một nhóm.

**2. Rủi ro khi nhiều cột quan trọng chung một nhóm**

Nếu nhiều cột được scale mạnh cùng rơi vào một nhóm 128 số, một trong số chúng dễ thành số lớn nhất nhóm. Δ giãn ra, cả nhóm bị thô đi, kể cả các weight quan trọng khác trong nhóm đó.

Tuy vậy, chỉ khoảng 1% số cột là quan trọng, nên trung bình mỗi nhóm 128 số có khoảng 1 cột như vậy. Rủi ro này có nhưng không phổ biến.

**3. Bước tìm α giúp cân bằng**

Khi tìm α, AWQ **nén thử với đúng cách chia nhóm thật** rồi đo sai số ở đầu ra. Nếu một α lớn khiến nhiều nhóm bị giãn vạch, sai số đo được sẽ tăng và α đó không được chọn. Vì vậy bước tìm α **tự cân bằng** giữa lợi ích bảo vệ weights quan trọng và rủi ro làm thô các weight khác. Bước clipping (cắt bớt số lớn nhất mỗi nhóm) hỗ trợ thêm.

---

> Các số mô phỏng trong tài liệu được tính trên một tầng giả lập, nên chỉ để minh họa cơ chế. Mức cải thiện trên model thật sẽ khác. Các số VRAM được ước lượng từ kiến trúc model, chưa phải số đo thực tế.
