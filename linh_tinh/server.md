# Máy chủ nhóm — hiểu từ số 0 rồi tự dựng giống hệ thống hiện tại

Tài liệu này dành cho người **chưa biết công nghệ**. Đọc lần lượt. Mỗi mục sau dựa trên mục trước. Đọc xong phải hình dung được máy n2nai đang làm gì, và **tự dựng một máy tương tự** cho nhóm.

Hệ thống mẫu: máy đang dùng (`dev-chung`) — Ubuntu, nhiều tài khoản, Docker dùng chung, Traefik cổng 80, GPU RTX 3070 Ti, tên miền `*.n2nai.io`.

**Không** dùng tài liệu này để deploy 8 phòng ngay. Đây là nền. Deploy phòng: `UEL-Innovation/docs/`.

---

## Cách đọc

1. Phần A — bức tranh một trang.
2. Phần B — khái niệm theo thứ tự (đừng nhảy).
3. Phần C — máy hiện tại map vào khái niệm.
4. Phần D — checklist dựng máy (bạn là **quản trị**, có mật khẩu root).
5. Phần E — sau khi máy sẵn, mỗi người làm gì.
6. Phần F — bảng tra nhanh.

Gặp chữ in `như thế này` = tên kỹ thuật. Lần đầu sẽ được giải. Lần sau dùng lại.

---

# Phần A. Bức tranh một trang

Nhóm không ngồi chung một laptop. Mỗi người có laptop riêng, **gửi lệnh** tới **một máy lớn** đặt chỗ khác. Máy lớn chạy nhiều **hộp** (container). Mỗi hộp là một website/API/cơ sở dữ liệu. Một “người gác cổng” (Traefik) nhìn **tên miền** trên yêu cầu rồi đẩy vào đúng hộp. Internet bên ngoài chỉ thấy HTTPS sau khi quản trị **duyệt mở**.

```text
Laptop của bạn
    │  SSH (đường hầm mật mã, thường qua Cloudflare Access)
    ▼
Máy chủ Linux (Ubuntu)  ←  nhiều tài khoản: vanlg, thuanntk, …
    │
    ├── /home/vanlg/          thư mục nhà của Văn (code clone riêng)
    ├── /home/thuanntk/       thư mục nhà của Thuận
    ├── /opt/traefik/         người gác cổng (một lần, quản trị cài)
    ├── /srv/du_an/           chỗ chung cho dự án KHÔNG dùng Git
    └── Docker (dùng chung cả nhóm)
            ├── hộp Traefik     nghe cổng 80 trong máy
            ├── hộp uel-bge     GPU, mô hình chữ → số (embedding)
            ├── hộp phòng HC    app + mongo + qdrant của Thuận
            └── hộp phòng CTSV  app + mongo + qdrant của Kiên

Internet
    │  https://uel-troly-hc.n2nai.io
    ▼
Cloudflare (HTTPS + có thể chặn/mở tên miền)
    ▼
Traefik trên máy  →  đúng hộp phòng HC
```

Ba lớp người:

| Vai | Việc | Có mật khẩu root / sudo? |
|---|---|---|
| **Quản trị máy** (thầy / bạn khi tự dựng) | Cài Ubuntu, tạo tài khoản, Docker, Traefik, tên miền, GPU, backup | Có |
| **Lead dự án** (Văn) | Quy tắc Git, duyệt merge, `xin-mo` tên miền phòng | Không |
| **Dev** (Thuận, Kiên, Vinh, …) | Clone code vào nhà mình, `docker compose up` phòng mình | Không |

Docker **dùng chung**. Không sudo vẫn tạo được hộp. Vì thế: chỉ `down` hộp **của mình**, không xóa hộp người khác, không để mật khẩu trong Git.

---

# Phần B. Khái niệm theo thứ tự

## B1. Máy tính là gì

**Phần cứng:** vỏ sắt có thể sờ — CPU (bộ não tính toán), RAM (bàn làm việc tạm, tắt máy là mất), ổ đĩa (tủ hồ sơ, tắt máy vẫn còn), GPU (chip vẽ/tính song song, dùng cho mô hình AI), card mạng.

**Phần mềm:** lệnh viết sẵn để phần cứng làm việc. Không sờ được.

**Hệ điều hành:** phần mềm gốc, cho phần mềm khác chạy. Máy nhóm dùng **Linux**, bản **Ubuntu 24.04**. Windows/macOS là hệ điều hành khác — laptop bạn có thể Windows, máy chủ vẫn Ubuntu.

**Máy chủ (server):** máy bật 24/7, người khác kết nối vào qua mạng. Không cần màn hình. Laptop là **máy khách (client)** — bạn gõ, máy chủ làm.

**Điện toán đám mây / VPS:** thuê máy chủ của công ty (không mua thùng máy). Vẫn là một máy Linux. Máy n2nai gần với “một máy vật lý/VM mạnh cho cả nhóm”, không phải mỗi người một VPS.

---

## B2. File, thư mục, đường dẫn

Mọi thứ trên Linux là **file** trong **cây thư mục** bắt đầu từ `/` (gốc).

| Đường dẫn | Nghĩa đời thường |
|---|---|
| `/home/vanlg/` | Nhà của tài khoản `vanlg`. Ký hiệu tắt: `~/` |
| `/home/vanlg/UEL-Innovation` | Repo chatbot trong nhà Văn |
| `/opt/` | Phần mềm cài sẵn cho máy (Traefik, Jupyter) |
| `/srv/du_an/` | Kho dữ liệu/dự án chung, không Git |
| `/var/lib/` | Dữ liệu hệ thống (ví dụ hàng đợi `xin-mo`) |
| `/etc/` | File cấu hình máy |

**Đường dẫn tuyệt đối** bắt đầu `/` (địa chỉ đầy đủ). **Tương đối** tính từ chỗ đang đứng.

**Quyền file:** chủ — nhóm — người khác; đọc / ghi / chạy. Dev không ghi được `/opt/traefik` vì không phải chủ và không sudo.

---

## B3. Terminal, lệnh, shell

**Terminal:** cửa sổ chữ, không chuột là chính. Bạn gõ **lệnh**, máy trả chữ.

**Shell (Bash):** chương trình đọc lệnh. File `~/.bashrc` chạy mỗi lần mở terminal — chỗ thêm PATH (xem B16).

Cú pháp: `lệnh  đối-số`. Ví dụ `cd ~/UEL-Innovation` = “đi vào thư mục đó”.

Lệnh hay dùng:

| Lệnh | Việc |
|---|---|
| `pwd` | đang đứng đâu |
| `ls` | liệt kê file |
| `cd thư-mục` | đi vào |
| `cat file` | in nội dung |
| `nano file` | sửa file chữ |
| `echo chữ` | in chữ ra |
| `man lệnh` | sách hướng dẫn (nếu có) |

Ký hiệu: `~` = nhà bạn. `$` trong tài liệu = “gõ phần sau dấu này”, **đừng gõ dấu `$`**.

---

## B4. Tài khoản Linux, nhóm, sudo

Một máy nhiều **tài khoản** (`vanlg`, `thuanntk`, …). Mỗi người một nhà `/home/...`. Đăng nhập = hệ thống biết bạn là ai.

**UID:** số nội bộ của tài khoản (vanlg = 1000, thuanntk = 1001, …).

**Nhóm (group):** túi quyền. Máy này:

- `docker` — được nói chuyện với Docker (tạo hộp).
- `nhom` — được vào `/srv/du_an`.

**sudo:** “làm với quyền quản trị”. Dev **không có sudo** để không cài lung tung, không xóa máy. Cần cài Node/Python hệ thống? Quản trị cài một lần, hoặc dùng bộ dùng chung (B16), hoặc để **trong Docker**.

**root:** tài khoản tối cao. Chỉ quản trị.

Quy tắc vàng: trên máy dùng chung, **đừng copy khóa SSH laptop vào nhà mình** — người cùng nhóm Docker có thể đọc file nhà người khác nếu quyền lỏng. Tạo khóa **riêng cho máy này**, có passphrase.

---

## B5. Mạng: IP, cổng, DNS, HTTP

**IP:** số nhà trên mạng. Trong máy: `127.0.0.1` = “chính máy này” (localhost).

**Cổng (port):** cửa số trên một IP. Máy một IP, nhiều cửa. Ví dụ:

- 22 = SSH
- 80 = HTTP (web chưa mã hóa)
- 443 = HTTPS (web có mã hóa)

Hai chương trình không chiếm cùng một cổng.

**HTTP:** ngôn ngữ trình duyệt nói với web. Gửi **yêu cầu** (mở trang, bấm nút), nhận **phản hồi** (HTML, JSON, mã 200/404/502).

**Host header:** trong yêu cầu HTTP có dòng “tôi đang hỏi tên miền nào”. Cùng cổng 80, Traefik đọc dòng này để chọn hộp.

**DNS:** sổ điện thoại Internet. Tên `uel-troly-hc.n2nai.io` → một địa chỉ IP (hoặc tới Cloudflare rồi Cloudflare mới tới máy bạn).

**Domain / tên miền:** tên mua được (`n2nai.io`). **Subdomain:** tên con (`dev-shop.n2nai.io`, `uel-troly-hc.n2nai.io`).

Thử trong máy (chưa ra Internet):

```bash
curl -H "Host: uel-troly-hc.n2nai.io" http://localhost/
```

Nghĩa: hỏi cổng 80 máy này, giả vờ đang mở tên miền đó. Trả 200 = Traefik đã biết hộp. Trả 404 = chưa gắn nhãn đúng.

---

## B6. HTTP vs HTTPS, chứng chỉ, cookie

**HTTP** đi trần — ai ngồi giữa đường có thể đọc. **HTTPS** bọc mật mã (TLS). Ổ khóa trên trình duyệt = HTTPS.

**Chứng chỉ số:** giấy nói “tên miền này đúng là của tôi”. Cloudflare hoặc Let’s Encrypt cấp. Máy n2nai: HTTPS **do Cloudflare**, Traefik trong máy chỉ HTTP cổng 80 — Cloudflare dịch HTTPS bên ngoài thành HTTP bên trong.

**Cookie:** mẩu giấy trình duyệt giữ sau khi đăng nhập. `COOKIE_SECURE=true` = chỉ gửi cookie khi HTTPS. Trên Internet phải bật. Localhost có thể tắt khi thử.

**Origin:** “trang này đến từ tên miền nào”. Google Login chỉ cho origin đã khai (ví dụ `https://uel-troly-hc.n2nai.io`). Sai origin = bấm Đăng nhập không vào.

---

## B7. SSH — vào máy từ xa

**SSH:** kênh mật mã từ laptop → máy chủ. Không dùng TeamViewer cho việc gõ lệnh.

**Khóa SSH:** một cặp file.

- **Riêng** (`id_ed25519`) — mật khẩu siêu dài, **không gửi ai**.
- **Công** (`id_ed25519.pub`) — đưa cho máy chủ / GitLab / giảng viên.

Giống ổ khóa: công = ổ, riêng = chìa. Máy chỉ cất ổ. Mất chìa = người khác vào được nhà bạn.

**Passphrase:** mật khẩu mở file chìa trên laptop. Mất laptop mà có passphrase thì chìa khó dùng ngay.

**`~/.ssh/config`:** đặt biệt danh. Ví dụ `ssh n2nai-dev` thay vì gõ dài.

Máy n2nai **không mở SSH trần ra Internet**. Đi qua **Cloudflare Access** + chương trình `cloudflared` trên laptop. Đăng nhập email trường, nhận mã. Mọi phiên SSH **được ghi log**.

Tự dựng máy ở nhà/VPS: có thể SSH trực tiếp cổng 22 (đơn giản hơn), hoặc bắt chước Cloudflare Access (an toàn hơn, phức tạp hơn). Phần D nêu cả hai.

---

## B8. Git — nhiều người sửa code mà không đè file nhau

**Git:** sổ lịch sử file. Mỗi lần lưu có chủ đích = **commit**.

**Repository (repo):** một dự án Git. Chỗ trung tâm: GitLab (`gitlab.com/thaihongdanh93/uel-chatbot`). Mỗi người **clone** một bản vào nhà mình. Không ngồi chung một thư mục để code.

**Nhánh (branch):** bản sao lịch sử để làm một việc. `main` = bản ổn định. Dev làm trên `dev/thuanntk/hc-persona`.

**Merge Request (MR):** “xin đưa nhánh tôi vào `main`”. Văn đọc, merge. Không push thẳng `main`.

**Remote:** `origin` = GitLab. `git pull` lấy mới. `git push` gửi lên.

**`.gitignore`:** file bảo Git đừng theo dõi (`.env`, `node_modules`).

Không đưa lên Git: mật khẩu, `JWT_SECRET`, khóa Google, khóa SSH.

Vì sao không “cả nhóm sửa chung trong `/srv`”? Git không biết ai commit, identity gắn nhầm, Docker volume dễ đè nhau. Repo Git → mỗi người một clone → MR.

`/srv/du_an` chỉ cho dự án **không Git**, file dữ liệu lớn.

---

## B9. Docker — hộp cách ly trên cùng một máy

Cài Node/Python/Mongo **trực tiếp lên Ubuntu** thì hai dự án cãi phiên bản, một người `apt` làm hỏng người kia, và dev không có sudo.

**Docker:** chạy chương trình trong **container** (hộp). Hộp có hệ điều hành nhỏ, thư viện riêng, mạng riêng. Xóa hộp không xóa máy.

| Chữ | Nghĩa |
|---|---|
| **Image** | Công thức / bản chụp (bất biến). `mongo:7` là image Mongo. |
| **Container** | Hộp đang chạy từ image. |
| **Dockerfile** | File viết cách **build** image của mình (app phòng). |
| **Volume** | Tủ đồ **sống lâu hơn hộp**. Mongo/Qdrant để dữ liệu đây. Xóa hộp, volume còn. |
| **Network** | Mạng nội bộ giữa các hộp cùng một compose. Hộp `app` gọi `mongo` bằng tên `mongo`. |
| **`docker compose`** | File `docker-compose.yml` mô tả cả cụm hộp (app + mongo + qdrant). |
| **Project name** | Tên cụm. Máy này: `uel-hc-thuanntk`. Phải có **tên tài khoản**. |

Lệnh tối thiểu:

```bash
docker compose up -d --build   # dựng + chạy nền
docker compose ps              # hộp của thư mục này
docker compose ls              # mọi cụm trên máy (cả nhóm)
docker compose down            # tắt cụm ĐANG ĐỨNG TRONG thư mục này
docker compose logs -f app     # xem log
```

**`-d`:** chạy nền, trả terminal. **`--build`:** nấu lại image nếu Dockerfile/code đổi.

**Không `ports:`** trên máy này. Mở cổng host (`8000:8000`) thì hai người tranh cổng. Mọi web đi **Traefik cổng 80**, phân theo tên miền.

**`mem_limit`:** trần RAM từng hộp. Hết RAM máy → Linux **giết tiến trình ngẫu nhiên** (OOM). Đặt trần để một phòng không nuốt cả máy.

**`${USER:?}`** trong compose: bắt buộc có biến `USER`. Nếu viết `${USER:-dev}` thì khi VS Code/cron không có USER, mọi người thành project `uel-hc-dev` **đè nhau**.

**Nhóm `docker`:** Unix socket `/var/run/docker.sock` = cửa nói với Docker. Có nhóm docker = điều khiển **mọi** hộp trên máy (kể của người khác). Đây là lý do quy tắc “chỉ down của mình” và “không để secret thế giới đọc được trong home”.

---

## B10. Traefik — người gác cổng một cửa

Trình duyệt ngoài không biết cổng 8000 trong hộp. Chỉ nói: “mở `https://uel-troly-hc.n2nai.io`”.

**Reverse proxy:** chương trình ngồi cửa, đọc Host, chuyển vào hộp đúng.

Máy này dùng **Traefik v3**, `network_mode: host`, nghe **cổng 80**. Nó đọc **nhãn** trên container Docker:

```yaml
labels:
  - traefik.enable=true
  - traefik.http.routers.uel-hc-thuanntk.rule=Host(`uel-troly-hc.n2nai.io`)
  - traefik.http.services.uel-hc-thuanntk.loadbalancer.server.port=8000
```

Dịch:

1. Nhận diện hộp này.
2. Nếu Host = `uel-troly-hc.n2nai.io` thì đi tới router tên `uel-hc-thuanntk`.
3. Bên trong hộp, app nghe cổng 8000.

**Tên router phải duy nhất** trên cả máy. Hai hộp cùng Host → Traefik chia lung tung. Vì thế: lead mới `xin-mo` `uel-troly-hc`; người khác dùng `dev-<user>-uel-hc.n2nai.io` nội bộ.

Traefik **không** cấp HTTPS. Cloudflare (hoặc Caddy/Nginx + Let’s Encrypt nếu tự dựng) làm việc đó.

Hộp **không** dán nhãn Traefik (mongo, qdrant, GPU BGE) = Internet không vào được. Đúng vậy: cơ sở dữ liệu chỉ app trong mạng Docker gọi.

---

## B11. `xin-mo` — xin mở Internet

Trong máy, `curl` với Host giả **đã** ra trang. Internet **chưa** thấy, vì Cloudflare chưa trỏ tên miền đó vào máy, hoặc chưa duyệt.

Lệnh `xin-mo ten-du-an "ghi chú"`:

1. Kiểm tra tên hợp lệ.
2. Với trợ lý phòng: host = `uel-troly-<mã>.n2nai.io`. Còn lại: `dev-<tên>.n2nai.io`.
3. `curl` nội bộ — 404 thì từ chối (chưa gắn Traefik).
4. Ghi file vào `/var/lib/yeu-cau/` để quản trị duyệt.

Duyệt xong: `https://...` mở được. Lần sau `docker compose up --build` **không xin lại**.

Tự dựng: bạn có thể làm đơn giản hơn — tự thêm DNS + bật Cloudflare, không cần lệnh. Lệnh chỉ hữu ích khi **dev không được đụng DNS**.

---

## B12. Cloudflare (và vì sao máy “không mở 80 ra phố”)

**Cloudflare:** công ty đứng giữa Internet và máy bạn.

Việc nó làm trên n2nai:

- HTTPS (chứng chỉ).
- Ẩn IP thật của máy.
- **Access:** vào SSH phải qua email/mã.
- **Tunnel / Access SSH:** laptop chạy `cloudflared`, không cần mở cổng 22 trên router nhà.

Tự dựng mức tối thiểu: mua tên miền, trỏ A record về IP VPS, Caddy tự lấy chứng chỉ. Mức giống n2nai: thêm Cloudflare Tunnel + Access.

---

## B13. Ứng dụng web: frontend, backend, API, DB

**Frontend:** giao diện (React). Người nhìn thấy nút, ô chat.

**Backend / API:** não (FastAPI). Nhận câu hỏi, tra dữ liệu, gọi LLM.

**JSON:** chữ có cấu trúc, máy đọc được. API thường trả JSON.

**Cơ sở dữ liệu:**

- **MongoDB:** lưu hồ sơ, phiên, người dùng (tài liệu JSON).
- **Qdrant:** lưu **vector** (dãy số) để tìm câu gần nghĩa.

Mỗi phòng **một** Mongo + **một** Qdrant. Không share DB giữa phòng — cookie, FAQ, admin sẽ lẫn.

Chatbot phòng trên n2nai: **một** container `app` phục vụ cả giao diện đã build **và** API.

---

## B14. AI trong hệ này (đủ để vận hành, không thành nhà nghiên cứu)

**LLM:** mô hình chữ (Claude Haiku). Chạy **trên máy Anthropic**, gọi bằng `LLM_API_KEY`. Máy nhóm **không** chứa GPT.

**Embedding / BGE-M3:** biến câu thành vector 1024 số. Hai câu gần nghĩa → hai vector gần nhau. Chạy **trên GPU máy này**.

**RAG:** tìm đoạn tài liệu gần câu hỏi (Qdrant) rồi nhét vào LLM. Bot trả lời theo Excel đã nạp, không bịa nếu kịch bản đúng.

**Hugging Face / `hf-cache`:** kho mô hình. File BGE nặng. Volume Docker `hf-cache` dùng **chung** — người đầu tải, người sau khỏi tải 20–40 phút.

Vì VRAM GPU chỉ ~8 GB và RAM máy 32 GB: **một** hộp `uel-bge`, 8 phòng gọi HTTP `http://uel-bge:8080`. Không để mỗi phòng tự nhét BGE vào RAM.

P.Mẫu (`starter/`) có thể tự nạp BGE (bản demo). Tám phòng **không**.

---

## B15. GPU, VRAM, CDI

**GPU:** chip song song. **VRAM:** RAM **trên card**, không phải RAM máy. RTX 3070 Ti ≈ 8 GB VRAM. Hai mô hình lớn cùng lúc = đầy, máy chậm hoặc rớt hộp.

**NVIDIA Container Toolkit / CDI:** cách cho hộp Docker **thấy** GPU (`nvidia.com/gpu=all`). Trên máy n2nai **không** dùng `--gpus all` kiểu cũ.

Tắt hộp GPU khi không cần. `uel-bge` để `restart: unless-stopped` vì cả nhóm cần.

---

## B16. Node, npm, Python, venv — khi không vào Docker

**Node.js / npm:** chạy/build frontend (React).

**Python / pip:** backend, pytest.

Máy n2nai **không** `apt install nodejs` (cần sudo). Văn để bộ dùng chung:

```bash
source /home/vanlg/shared-tools/env.sh
```

**venv:** “túi Python riêng từng dự án”, không cài pip vào máy.

Dev hàng ngày **ưu tiên Docker compose**. Node/venv chỉ khi sửa UI/API có reload nhanh.

---

## B17. Biến môi trường và `.env`

Chương trình đọc cấu hình từ **biến môi trường** (`JWT_SECRET`, `GOOGLE_CLIENT_ID`, …). File `.env` = danh sách biến, **không commit**.

`.env.example` = mẫu trống, được commit.

Hai người hai `.env`. Cùng code, khác secret, khác `N2NAI_HOST`.

---

## B18. RAM, OOM, snapshot

Máy mẫu: **8 CPU, 32 GB RAM, ổ lớn**.

Ngân sách thô:

| Hạng | RAM |
|---|---|
| Hệ + Traefik + Jupyter + việc khác | vài GB |
| `uel-bge` | ~8 GB |
| Một phòng (app 2g + Qdrant 2g + Mongo 0,5g) | ~4,5 GB |
| Hai phòng + BGE | ~17 GB — vừa |
| Tám phòng + BGE | quá — **cấm** |

**OOM killer:** hết RAM, Linux giết hộp. Triệu chứng: trang 502, `docker ps` hộp Exited.

Máy n2nai **snapshot** container mỗi đêm, giữ 7 ngày. Volume (Mongo/Qdrant) cần backup riêng nếu dữ liệu quý — snapshot không thay backup DB.

---

## B19. Jupyter trên máy dùng chung

Quản trị có Jupyter để **xem** home học viên (đọc). Không phải chỗ code chính. Code = Git + editor (Cursor / VS Code Remote SSH).

---

## B20. VS Code / Cursor Remote SSH

Editor trên laptop, file nằm trên máy chủ. Terminal trong editor = terminal máy chủ. Cẩn thận: task/cron có thể **không có biến `USER`** → compose `${USER:?}` sẽ fail (đúng, để khỏi đè). Gõ `export USER=$(id -un)` nếu cần.

---

# Phần C. Máy hiện tại = các khái niệm ghép lại

Thông số thực tế lúc viết:

| Mục | Giá trị |
|---|---|
| Hostname | `dev-chung` |
| OS | Ubuntu 24.04.5 |
| CPU / RAM | 8 / 32 GiB |
| GPU | RTX 3070 Ti, NVIDIA Container Toolkit 1.20 |
| Docker | 29.x, Compose 2.40 |
| Traefik | v3.6, host network, cổng 80 |
| Tài khoản | `vanlg` `thuanntk` `vinhnq` `kiennck` `danhth` |
| Nhóm | `docker`, `nhom` |
| Sudo dev | không |
| Volume mô hình | `hf-cache` (external) |
| Lệnh mở web | `/usr/local/bin/xin-mo` |
| Hàng đợi mở web | `/var/lib/yeu-cau/` |
| SSH vào | `ssh-dev.n2nai.io` + `cloudflared` |
| Tên miền thử | `dev-<tên>.n2nai.io` |
| Tên miền 8 phòng | `uel-troly-<mã>.n2nai.io` |

Luồng một trang phòng HC ra Internet:

1. Thuận SSH vào, clone repo vào `~/UEL-Innovation`.
2. `uel-bge` đã up (GPU).
3. `cd ~/UEL-Innovation/phong-hanh-chinh` → `.env` có `N2NAI_HOST=uel-troly-hc.n2nai.io`.
4. `docker compose up -d --build` → ba hộp + nhãn Traefik.
5. `curl -H "Host: uel-troly-hc.n2nai.io" http://localhost/` = 200.
6. `xin-mo uel-troly-hc "chatbot phòng hành chính"`.
7. Quản trị duyệt DNS/Cloudflare.
8. Trình duyệt: `https://uel-troly-hc.n2nai.io`.

---

# Phần D. Tự dựng một máy chủ nhóm (bạn là quản trị)

Làm **một lần**. Máy thử nghiệm có thể nhỏ hơn. Muốn giống n2nai: bám cột “đề xuất”.

## D0. Quyết định hình dạng

Có hai kiểu. Kiểu 1 đủ dùng cho nhóm 4–8 người học Docker.

**Kiểu 1 — một máy Ubuntu trần (khuyên lần đầu)**

Mua VPS hoặc PC để bàn: Ubuntu 24.04, IP công cộng (hoặc Cloudflare Tunnel nếu ở nhà không có IP tĩnh). Cài Docker, Traefik, tạo user. SSH cổng 22 (khoá, tắt đăng nhập mật khẩu).

**Kiểu 2 — giống n2nai (phức tạp)**

Máy ngoài (hypervisor) chạy Cloudflare Tunnel/Access. Bên trong: **một container/VM lớn** `dev-chung` (8 CPU, 32 GB, GPU passthrough) — mọi dev SSH vào **cùng** container đó. Cần GPU passthrough, CDI, snapshot. Làm kiểu 1 chạy ổn rồi hãy lên kiểu 2.

Tài liệu dưới đây = **kiểu 1**, có ghi chú chỗ nào khác kiểu 2.

## D1. Phần cứng / VPS

Tối thiểu để “nhiều người + 1–2 web + 1 mô hình nhỏ”:

| | Tối thiểu học Docker | Gần máy hiện tại |
|---|---|---|
| CPU | 4 | 8 |
| RAM | 16 GB | 32 GB |
| Ổ | 100 GB SSD | 300 GB+ |
| GPU | không bắt buộc | NVIDIA 8 GB VRAM |
| Mạng | IP public hoặc Tunnel | Cloudflare |

Không GPU: bỏ `uel-bge`, chạy embedding hash/CPU (chậm) hoặc gọi API embedding trả phí.

## D2. Cài Ubuntu, cập nhật, múi giờ

Cài Ubuntu Server 24.04. User quản trị **có sudo**. SSH vào bằng khóa. Tắt login mật khẩu khi khóa đã chạy.

```bash
sudo apt update && sudo apt upgrade -y
sudo timedatectl set-timezone Asia/Ho_Chi_Minh
```

Firewall: chỉ mở 22 (SSH) và 80/443 nếu web đi thẳng. Nếu Cloudflare Tunnel: máy **không** cần mở 80/443 ra phố.

## D3. Tạo tài khoản dev

Với mỗi người:

```bash
sudo adduser thuanntk          # mật khẩu mạnh, hoặc chỉ khóa SSH
sudo mkdir -p /home/thuanntk/.ssh
sudo nano /home/thuanntk/.ssh/authorized_keys   # dán public key họ gửi
sudo chown -R thuanntk:thuanntk /home/thuanntk/.ssh
sudo chmod 700 /home/thuanntk/.ssh
sudo chmod 600 /home/thuanntk/.ssh/authorized_keys
```

Nhóm chung:

```bash
sudo groupadd nhom
sudo usermod -aG nhom thuanntk
sudo mkdir -p /srv/du_an
sudo chown root:nhom /srv/du_an
sudo chmod 2775 /srv/du_an     # bit setgid: file mới cùng nhóm nhom
```

**Không** thêm dev vào `sudo`. Tạo sẵn `~/` và thư mục repo trống nếu muốn họ clone đúng chỗ.

## D4. Docker

Cài Docker Engine + plugin Compose theo tài liệu chính thức Ubuntu (không copy lệnh cũ từ blog 2019). Sau khi cài:

```bash
sudo usermod -aG docker thuanntk
# họ phải đăng xuất SSH rồi vào lại mới có nhóm docker
```

Kiểm tra **bằng tài khoản dev** (không sudo):

```bash
docker run --rm hello-world
docker compose version
```

Tạo volume cache mô hình:

```bash
docker volume create hf-cache
```

Giới hạn mặc định: nhắc nhóm đặt `mem_limit` trong compose. Máy 32 GB: xem B18.

## D5. GPU (nếu có)

1. Driver NVIDIA trên Ubuntu (không chỉ CUDA toolkit rối).
2. `nvidia-smi` ra tên card.
3. NVIDIA Container Toolkit.
4. CDI: container dùng `devices: [nvidia.com/gpu=all]` như máy này, không `--gpus` nếu môi trường giống n2nai.

Thử:

```bash
docker run --rm --device nvidia.com/gpu=all ubuntu nvidia-smi
```

## D6. Traefik một lần

`/opt/traefik/docker-compose.yml` (ý tưởng giống máy này):

```yaml
services:
  traefik:
    image: traefik:v3.6
    restart: unless-stopped
    network_mode: host
    command:
      - --providers.docker=true
      - --providers.docker.exposedbydefault=false
      - --entrypoints.web.address=:80
      - --entrypoints.web.forwardedHeaders.insecure=true
      - --api.dashboard=false
      - --accesslog=true
    volumes:
      - /var/run/docker.sock:/var/run/docker.sock:ro
```

```bash
cd /opt/traefik
sudo docker compose up -d
```

`exposedbydefault=false` = hộp không dán `traefik.enable=true` thì **không** ra web. Bắt buộc.

Dashboard Traefik để `false` khi máy có thật — đừng mở không mật khẩu.

## D7. Tên miền và HTTPS

**Cách A — VPS có IP, tự HTTPS (đơn giản)**

- Mua domain.
- DNS A: `*.tenban.dev` → IP VPS (hoặc từng subdomain).
- Trước Traefik, hoặc thay Traefik bằng Caddy (Caddy tự Let’s Encrypt cổng 443).
- Nếu giữ Traefik cổng 80: thêm entrypoint 443 + certificate resolver Let’s Encrypt (đọc docs Traefik, làm cẩn thận rate-limit).

**Cách B — giống n2nai (Cloudflare)**

- Domain vào Cloudflare.
- Cài `cloudflared` trên máy, tạo Tunnel, public hostname `*.tenban.dev` → `http://localhost:80` (Traefik).
- Cloudflare SSL mode phù hợp (thường Flexible nếu trong máy HTTP, hoặc Full nếu có TLS trong máy).
- Access: policy email nhóm mới SSH / mới vào web nếu muốn.

Dev compose **luôn** viết:

- không `ports:`
- `Host(\`dev-<du-an>.tenban.dev\`)` hoặc quy ước bạn đặt
- tên router có **tên user**

## D8. Lệnh xin mở (tuỳ chọn)

Nếu bạn tự trỏ DNS thì bỏ bước này.

Nếu muốn giống `xin-mo`:

```bash
sudo mkdir -p /var/lib/yeu-cau
sudo chmod 1777 /var/lib/yeu-cau    # sticky bit: xóa được file mình tạo
```

Script `/usr/local/bin/xin-mo`: nhận tên, `curl -H "Host: ..." http://localhost/`, ghi file. Bạn (quản trị) cron hoặc ngồi duyệt: thêm hostname Cloudflare.

Quy tắc tên: chữ thường, số, gạch ngang. Tên miền đặc biệt (8 phòng) map tay trong `case`.

## D9. Bộ công cụ không sudo (tuỳ chọn)

Nếu dev cần `node` ngoài Docker: giải nén Node LTS vào `/opt/shared-tools` hoặc `/home/admin/shared-tools`, file `env.sh` thêm PATH, mỗi người `source` trong `.bashrc`. Không `apt install` từng nhà.

Python: `virtualenv.pyz` hoặc cài `python3-venv` **một lần bằng sudo** cho cả máy (gọn hơn n2nai).

## D10. SSH an toàn hơn

- Chỉ khóa, `PasswordAuthentication no`.
- Fail2ban hoặc Cloudflare Access.
- Log: `journalctl -u ssh`. Máy n2nai ghi cả nội dung phiên — mức đó cần phần mềm audit riêng, không bắt buộc lần đầu.
- WinSCP/SFTP: cùng SSH. Dự án code dùng Git, SFTP cho file dữ liệu.

## D11. Backup

| Cái | Cách |
|---|---|
| Code | Git (GitLab/GitHub), không backup home thay Git |
| Volume Docker | `docker volume ls` + định kỳ `tar` hoặc plugin backup |
| `/srv/du_an` | rsync ra đĩa khác |
| Cấu hình `/opt/traefik` | Git riêng (private) hoặc copy |

Thử **restore** một lần, đừng chỉ backup.

## D12. Kiểm tra máy “sống” trước khi gọi nhóm vào

- [ ] Dev SSH bằng khóa, **không** sudo.
- [ ] `docker compose` chạy được không sudo.
- [ ] Traefik lên, `curl http://localhost/` không 502 toàn cục.
- [ ] Một dự án mẫu: compose + nhãn Host, `curl -H "Host: ..." http://localhost/` = 200.
- [ ] HTTPS công khai (nếu đã DNS) mở từ điện thoại 4G (không Wi‑Fi nhà) — để chắc không chỉ “máy bạn thấy”.
- [ ] `docker compose ls` thấy nhau; nhắc: chỉ down tên mình.
- [ ] Volume `hf-cache` tồn tại nếu dùng mô hình.
- [ ] Không commit `.env` — nói rõ trong README nhóm.

## D13. Tài liệu cho thành viên (bạn phải viết 1 trang)

Copy cấu trúc [monitor.n2nai.io/huong-dan](https://monitor.n2nai.io/huong-dan/):

1. SSH lần đầu.
2. Khóa Git riêng trên máy này.
3. Mẫu `docker-compose.yml` (không `ports:`, nhãn Traefik, GPU nếu có).
4. `curl -H Host`.
5. `xin-mo` (nếu có).
6. RAM / GPU / `down` khi xong.
7. Cấm.

Không để họ đoán.

---

# Phần E. Thành viên làm gì sau khi máy sẵn

Không lặp toàn bộ `huong-dan-nhom.md`. Thứ tự sống còn:

1. SSH vào **tài khoản mình**.
2. Tạo khóa Git **trên máy này**, gắn GitLab.
3. `git clone` vào `~/` (không `/srv` nếu dự án có Git).
4. `git config user.name` / `user.email` **của mình**.
5. Bật dịch vụ dùng chung nếu chưa (`uel-bge`).
6. `cp -n .env.example .env`, điền secret.
7. `docker compose up -d --build` trong thư mục dự án mình.
8. `curl -H "Host: ..." http://localhost/` trước khi khoe URL.
9. Lead mới `xin-mo`.
10. Xong buổi: `down` stack mình nếu RAM chật; không `down` BGE / Traefik / nhà người khác.

---

# Phần F. Bảng tra nhanh

| Nghe chữ này | Hiểu là |
|---|---|
| Linux / Ubuntu | Hệ điều hành máy chủ |
| User / home | Tài khoản và nhà trên đĩa |
| sudo / root | Quyền quản trị — dev không có |
| SSH / khóa | Đăng nhập từ xa không mật khẩu web |
| Cloudflare Access | Cổng kiểm tra người trước khi SSH |
| Git / nhánh / MR | Sổ code + xin nhập `main` |
| Docker / compose | Hộp chạy app, mô tả bằng YAML |
| Volume | Ổ dữ liệu sống lâu hơn hộp |
| Traefik | Gác cổng: tên miền → hộp |
| Host header | Dòng “tôi hỏi trang nào” |
| `ports:` | Cấm trên máy nhóm — tranh cổng |
| `.env` | Bí mật, không Git |
| DNS / domain | Tên → đường tới máy hoặc Cloudflare |
| HTTPS / TLS | Web có ổ khóa |
| Reverse proxy | Traefik / Caddy / Nginx vai trò gác cổng |
| GPU / VRAM | Card AI, bộ nhớ trên card |
| Embedding / BGE | Câu → vector, tìm gần nghĩa |
| LLM / API key | Não chữ thuê ngoài, trả tiền theo lần gọi |
| Mongo / Qdrant | Kho hồ sơ / kho vector |
| OOM | Hết RAM, máy giết hộp |
| `xin-mo` | Xin quản trị mở tên miền ra Internet |
| `${USER:?}` | Bắt buộc tên người, tránh đè stack |

---

# Phần G. Lộ trình học (nếu đọc một lần chưa thấm)

Làm tay, từng bước, trên **máy ảo nhà** trước khi đụng máy nhóm:

1. Cài Ubuntu VM, tạo 2 user, SSH bằng khóa giữa hai VM.
2. User không sudo, chỉ `echo` `ls` `nano`.
3. Cài Docker, user vào nhóm docker, chạy `nginx` trong container **có** `ports: 8080` — hiểu cổng.
4. Thêm Traefik, **bỏ** `ports:`, dán nhãn Host `a.test` và `b.test`, `curl -H Host`.
5. Hai user mỗi người một compose, tên project có `$USER`, cố tình trùng Host — xem hỏng, rồi sửa.
6. File `.env`, cố `git add` — thấy vì sao phải ignore.
7. (Tuỳ) GPU: một container `nvidia-smi`.
8. (Tuỳ) Cloudflare Tunnel trỏ `thu.tenban.dev` vào Traefik.

Xong 1–6 là đã hiểu 90% máy hiện tại.

---

# Không làm khi tự dựng

- Mở Docker daemon ra Internet.
- Cho cả nhóm sudo “cho nhanh”.
- Một Mongo cho 8 phòng.
- Tám stack BGE cùng lúc.
- Commit `.env`.
- `ports:` 80/443 trên app — tranh Traefik.
- Copy khóa SSH cá nhân lên máy dùng chung.
- `docker compose down` ở thư mục người khác / `down` Traefik.
- Tên compose `${USER:-dev}`.

---

*Viết cho thư mục `G_VAN`. Máy mẫu: n2nai `dev-chung`, 2026-11-25. Khi cài phiên bản Docker/Traefik, lấy docs hiện hành — số phiên bản trong file này chỉ là ảnh chụp lúc viết.*
