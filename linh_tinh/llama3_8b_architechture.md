<p align="center">
  <img src="../linh_tinh/images/kien_truc_llm_hien_dai_llama3_8b.png" alt="Kiến trúc LLM hiện đại - Llama 3 8B" width="800" style="max-width: 100%; height: auto; border-radius: 8px;" />
</p>

## Ý nghĩa từng bước

**Chuẩn bị**

1. **Embedding:** tra bảng để đổi mỗi token thành 4.096 số. Lúc này "nó" chỉ mang nghĩa chung, chưa biết đang chỉ ai.

**Attention: các token trao đổi thông tin**

2. **RMSNorm:** đưa vector của mọi token về cùng độ lớn mà vẫn giữ tỷ lệ giữa các số bên trong, để token có số to không lấn át token khác.
3. **Tạo Q, K, V:** "nó" tạo Q để hỏi "tôi đang chỉ ai?". Các token khác đưa ra K để được tìm thấy và V để cung cấp nội dung. Với GQA, cứ 4 head Q dùng chung một bộ K-V nên KV cache nhỏ đi 4 lần.
4. **RoPE:** xoay Q và K một góc tùy theo vị trí. Nhờ đó Q·K phụ thuộc cả vào khoảng cách giữa hai token, và mô hình biết thứ tự từ.
5. **Tính mức chú ý:** Q·K chấm điểm, chia √128 để điểm không quá lớn, mask che các token phía sau, softmax đổi điểm thành tỷ lệ. "nó" dồn 94% vào "Con mèo".
6. **Trộn V, nhân W_O:** lấy V của từng token theo tỷ lệ trên, rồi `W_O` trộn kết quả của 32 head.
7. **Cộng skip:** vector "nó" cũ được giữ nguyên và cộng thêm thông tin "là con mèo".

**FFN: từng token tự xử lý**

8. **RMSNorm:** chuẩn hóa lại trước khi vào FFN.
9. **SwiGLU:** giãn thành hai nhánh. Nhánh nội dung chứa các đặc điểm, nhánh cổng quyết định mỗi đặc điểm được đi qua bao nhiêu, rồi hai nhánh nhân với nhau.
10. **Nén:** gom các đặc điểm được giữ lại về 4.096 số.
11. **Cộng skip:** ghi kết quả vào vector. Bước 2 đến 11 lặp lại 32 lần, vector hiểu ngữ cảnh ngày càng sâu.

**Đưa ra kết quả**

12. **RMSNorm, Linear:** lấy vector của token cuối cùng và chấm điểm cho cả 128.256 token trong từ vựng.
13. **Softmax, chọn token:** đổi điểm thành xác suất và chọn, ở đây là "mệt". Token này được nối vào câu rồi quy trình lặp lại.

## Khác gì so với hình trước?

| Phần | GPT-3 (hình trước) | Kiểu Llama 3 | Lý do đổi |
|---|---|---|---|
| Chuẩn hóa | LayerNorm | RMSNorm | Tính ít hơn, chất lượng tương đương |
| Vị trí | Cộng ở embedding | RoPE trong attention | Nắm khoảng cách tương đối tốt hơn |
| K, V | Mỗi head một bộ | GQA, dùng chung | Tiết kiệm bộ nhớ khi sinh chữ |
| Kích hoạt | GELU (mình vẽ ReLU) | SwiGLU | Lọc đặc điểm linh hoạt hơn |

Bộ khung vẫn y nguyên: norm → attention → cộng → norm → FFN → cộng.

Một số mô hình lớn còn đổi thêm hai chỗ. MoE thay một FFN bằng nhiều FFN nhỏ, mỗi token chỉ đi qua vài cái. MLA nén K và V để cache nhỏ hơn nữa. DeepSeek-V3 dùng cả hai.

Các thông số trên là theo hiểu biết của mình, vì chat này chưa bật tìm kiếm web. Nếu bạn cần trích dẫn, hãy đối chiếu với file `config.json` của mô hình.