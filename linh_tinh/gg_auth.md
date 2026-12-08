# Luồng xác thực Google và backend — hệ thống Trợ lý UEL

Tài liệu này giải thích **cách hệ thống đang chạy thật** nhận diện người dùng: từ nút Google trên trình duyệt, qua backend cổng, sang từng chatbot phòng. Không mật khẩu. Không Postgres. Không OAuth redirect kiểu “Google rồi nhảy về `/callback`”.

Nguồn: code `UEL-Innovation` — cổng `portal/`, chatbot mẫu `starter/chatbot-api` (8 phòng clone cùng bộ auth). Host production: `uel-troly.n2nai.io` và `uel-troly-<mã>.n2nai.io`.

---

## 1. Đọc 5 phút: toàn bộ chuyện là gì?

Hệ thống có **một cổng** và **tám chatbot phòng**, mỗi cái một domain riêng.

| Chỗ | Host | Việc |
|---|---|---|
| Cổng | `https://uel-troly.n2nai.io` | Đăng nhập Google **một lần**, hiện 8 thẻ phòng |
| Chatbot phòng | `https://uel-troly-hc.n2nai.io` (và 7 host khác) | Hỏi đáp / quản trị tri thức của **đúng phòng đó** |
| P. Mẫu | `vanlg-uel-innovation.n2nai.io` | Demo; **không** có trên sảnh cổng |

Trình duyệt **không chia cookie** giữa cổng và phòng (hai host khác nhau, hệ thống **cố ý không** set `Domain=.n2nai.io`). Vì vậy:

1. Đăng nhập Google **trên cổng** → cookie `uel_portal` chỉ sống trên cổng.
2. Bấm «Vào phòng» → cổng phát **ticket một lần** (JWT, 60 giây) trên URL.
3. Phòng đổi ticket thành cookie `uel_session` của **chính phòng đó**.
4. Từ đó chatbot tin cookie phòng; không cần Google lần nữa **trên host đó**.

Vào thẳng `https://uel-troly-hc.n2nai.io` (bỏ qua cổng) vẫn được: Google **lần nữa trên phòng**, cookie chỉ trên phòng. Cổng không biết.

Hình dung: cổng là sảnh khách sạn (thẻ khách `uel_portal`). Mỗi phòng là một cửa riêng, khóa khác nhau (`uel_session`). Thẻ sảnh không mở cửa phòng. Nhân viên lễ tân đưa **phiếu 60 giây** để cửa phòng tự cấp chìa khóa rồi hủy phiếu.

```text
Người dùng
    │
    │  1. Bấm nút Google (Google Identity Services)
    ▼
Trình duyệt nhận ID token (JWT do Google ký)
    │
    │  2. POST /api/auth/google  { id_token }
    ▼
Backend kiểm với Google, xét email, set cookie HttpOnly
    │
    ├─ Cổng  → cookie uel_portal  (JWT_SECRET cổng)
    └─ Phòng → cookie uel_session (JWT_SECRET phòng + Mongo sessions)
```

---

## 2. Kiến trúc: ai nói chuyện với ai?

```text
                    ┌─────────────────────────────────────┐
                    │  Google Identity Services (GIS)     │
                    │  accounts.google.com/gsi/client     │
                    │  Client ID dùng chung cổng + 8 phòng│
                    └──────────────────┬──────────────────┘
                                       │ ID token
              ┌────────────────────────┼────────────────────────┐
              ▼                        ▼                        ▼
     ┌─────────────────┐    ┌─────────────────┐      ┌─────────────────┐
     │ Cổng portal-api │    │ Chatbot HC      │ ...  │ Chatbot BĐCL    │
     │ uel-troly       │    │ uel-troly-hc    │      │ uel-troly-bdcl  │
     │                 │    │                 │      │                 │
     │ Cookie:         │    │ Cookie:         │      │ Cookie:         │
     │  uel_portal     │    │  uel_session    │      │  uel_session    │
     │ Không Mongo     │    │ Mongo: users,   │      │ Mongo riêng     │
     │                 │    │ sessions,       │      │ từng phòng      │
     │                 │    │ sso_tickets     │      │                 │
     └────────┬────────┘    └────────▲────────┘      └────────▲────────┘
              │                      │                        │
              │  GET /api/portal/preview  (Bearer ticket 30s) │
              │  GET /api/auth/sso?ticket=  (ticket 60s)      │
              └──────────────────────┴────────────────────────┘
                         cùng PORTAL_SSO_SECRET
```

Cổng **không** lưu phiên vào Mongo. Cổng chỉ ký JWT vào cookie. Mỗi phòng có Mongo riêng: người dùng, phiên, ticket SSO đã dùng.

---

## 3. Google Identity Services — nút Google làm gì?

Hệ thống **không** dùng luồng OAuth cổ điển (redirect `/authorize` → `/callback` → `code` → `access_token`). Dùng **Google Identity Services (GIS)**: thư viện JS của Google vẽ nút, sau khi chọn tài khoản thì trả về **ID token**.

### 3.1. Trang web chuẩn bị nút

Cả cổng (`portal/portal-web/index.html`) và chatbot (`starter/chatbot-web/index.html`) nhúng:

```html
<script src="https://accounts.google.com/gsi/client" async defer></script>
```

Khi trang login hiện, frontend gọi `GET /api/auth/config` lấy `google_client_id` từ `.env` backend (không hard-code Client ID trên frontend production).

Rồi GIS:

1. `google.accounts.id.initialize({ client_id, callback })`
2. `google.accounts.id.renderButton(...)` — nút «Đăng nhập bằng Google», locale `vi`

Google chỉ cho nút chạy nếu **origin hiện tại** nằm trong *Authorized JavaScript origins* của Client ID trên Google Cloud. Cần:

- `https://uel-troly.n2nai.io`
- tám origin `https://uel-troly-<mã>.n2nai.io`
- (dev) `http://localhost:5173`

Thiếu origin cổng → nút sảnh không chạy. Thiếu origin phòng → login thẳng trên chatbot fail, dù sảnh vẫn được.

### 3.2. Người dùng bấm Google

Google hiện popup / One Tap, người dùng chọn tài khoản. GIS gọi `callback` với:

```js
response.credential  // đây chính là ID token (chuỗi JWT)
```

Frontend **không** tự tin chuỗi này. Nó gửi lên backend:

```http
POST /api/auth/google
Content-Type: application/json

{ "id_token": "<JWT do Google ký>" }
```

Cổng: `portal/portal-web/src/api.js` → `loginGoogle`.  
Phòng: `starter/chatbot-web/src/store/slices/authSlice.js` → `loginWithGoogle`.

Request mang `credentials: 'include'` để trình duyệt **nhận và gửi cookie**.

### 3.3. ID token là gì?

JWT do **Google** ký, không phải do UEL. Payload điển hình:

| Claim | Ý nghĩa |
|---|---|
| `iss` | `accounts.google.com` |
| `aud` | phải đúng `GOOGLE_CLIENT_ID` của hệ thống |
| `sub` | ID ổn định của tài khoản Google (không đổi khi đổi email display) |
| `email` | email đã chọn |
| `email_verified` | phải `true` |
| `exp` | hết hạn rất nhanh (thường vài phút) — chỉ dùng **một lần** lúc login |

Frontend có thể đọc payload nhưng **dễ giả**. Chỉ backend mới kiểm chữ ký Google.

---

## 4. Backend xác thực ID token (cổng và phòng giống nhau)

Cả hai dùng cùng hàm:

- Cổng: `portal/portal-api/app/google.py`
- Phòng: `starter/chatbot-api/app/services/auth_service.py`

```text
verify_oauth2_token(id_token, google.auth.transport.requests.Request(), audience=GOOGLE_CLIENT_ID)
```

Thư viện `google-auth`:

1. Lấy khóa công khai của Google (JWKS).
2. Kiểm chữ ký JWT.
3. Kiểm `aud` = Client ID của ta (token cấp cho app khác thì reject).
4. Kiểm `exp` chưa hết hạn.

Sau đó code tự kiểm thêm:

| Điều kiện | Lỗi |
|---|---|
| Không có `GOOGLE_CLIENT_ID` trên server | 503 |
| Token rỗng / chữ ký sai / hết hạn | 401 `invalid Google ID token` |
| Không có `email` | 401 |
| `email_verified` không true | 401 |
| Không có `sub` | 401 |

Chỉ khi **Google nói đúng** thì backend mới tin email. Client **không** được gửi `role` / `department_id` — model Pydantic `extra="ignore"`, bỏ mọi field lạ.

---

## 5. Luồng A — Đăng nhập trên cổng (sảnh)

File: `portal/portal-api/app/main.py` → `POST /api/auth/google`.

### 5.1. Ai được vào cổng?

Email đưa về chữ thường, rồi:

| Email | Vào cổng? |
|---|---|
| Kết thúc `@st.uel.edu.vn` | Có (sinh viên) |
| Kết thúc `@uel.edu.vn` (nhưng không phải `@st.uel…`) | Có (chuyên viên / giảng viên) |
| Có trong `portal/configs/admins.yaml` | Có (Gmail kỹ thuật, ví dụ `legiavan0210@gmail.com`) |
| Gmail khác, **và** ít nhất một phòng trả `is_admin: true` lúc preview | Có (admin phòng chưa nằm yaml cổng) |
| Còn lại | **403** — *Cổng chỉ dành cho email @st.uel.edu.vn, @uel.edu.vn hoặc quản trị phòng.* |

Đuôi `@st.uel.edu.vn` **xét trước** vì chuỗi đó cũng kết thúc bằng `@uel.edu.vn`. Nếu xét `@uel.edu.vn` trước, mọi sinh viên sẽ bị xếp nhầm chuyên viên.

Hàm: `can_enter_portal` + `resolve_audience` trong `portal/portal-api/app/security.py`. Nhánh Gmail-admin-phòng: cổng gọi song song preview 8 phòng (`any_admin`).

### 5.2. Cổng tạo phiên như thế nào?

Cổng **không** ghi Mongo. Chỉ:

1. Ký JWT HS256 bằng `JWT_SECRET` **của cổng**.
2. Set cookie `uel_portal`.

Payload JWT cổng:

| Trường | Giá trị |
|---|---|
| `sub` | Google `sub` |
| `email` | email thường |
| `aud` | luôn `uel-portal` |
| `iat` / `exp` | TTL mặc định **8 giờ** (`JWT_TTL_HOURS`) |

Cookie:

| Thuộc tính | Giá trị | Lý do |
|---|---|---|
| Tên | `uel_portal` | Không đụng cookie phòng |
| `HttpOnly` | có | JS không đọc được → giảm XSS đánh cắp phiên |
| `SameSite` | `Lax` | Gửi khi click link cùng site; chặn CSRF cross-site POST |
| `Secure` | `true` trên production (`COOKIE_SECURE`) | Chỉ HTTPS |
| `Path` | `/` | Toàn bộ cổng |
| `Max-Age` | 8 giờ | Trùng TTL JWT |
| `Domain` | **không set** | Chỉ host cổng, không lan sang `uel-troly-hc…` |

Response JSON: `{ authenticated, email, sub, audience }`. UI chuyển sang sảnh 8 thẻ.

### 5.3. Lần sau mở cổng

`GET /api/auth/me` đọc cookie, giải JWT (`aud` phải `uel-portal`). Hết hạn / sai chữ ký → `{ authenticated: false }` → hiện lại nút Google.

Đăng xuất: `POST /api/auth/logout` xóa cookie. Cổng không có danh sách phiên để thu hồi — hết cookie là hết phiên (chờ JWT tự hết hạn nếu ai copy được token; token nằm HttpOnly nên khó).

---

## 6. Sảnh: cổng hỏi từng phòng «người này được gì?»

Đã có cookie cổng. UI gọi `GET /api/rooms` (401 nếu chưa login).

Cổng **không** tự biết mảng / admin của từng phòng (dữ liệu nằm Mongo + yaml từng máy). Nó hỏi **song song 8 lần**:

```http
GET https://uel-troly-<mã>.n2nai.io/api/portal/preview
Authorization: Bearer <ticket preview>
```

Timeout mỗi phòng ~ **2,5 giây**. Không 200 → phòng coi như offline.

### 6.1. Ticket preview (không phải ticket vào phòng)

JWT khác loại, ký `PORTAL_SSO_SECRET` (chuỗi **chung** cổng + 8 phòng):

| Trường | Ý nghĩa |
|---|---|
| `typ` | `uel_portal_preview` |
| `email` | người đang đứng trên sảnh |
| `exp` | **30 giây** |

Phòng (`GET /api/portal/preview` trong `starter/chatbot-api/app/api/routes/portal.py`):

1. Thiếu `PORTAL_SSO_SECRET` → 503.
2. Thiếu / sai Bearer → 401.
3. `typ` phải `uel_portal_preview` (ticket SSO vào phòng **không** dùng được ở đây).
4. Đọc `admins` + `modules` **live** (Mongo nếu admin đã sửa trên `/quan-ly`, không chỉ yaml lúc start).
5. Trả `is_admin`, từng mảng `allowed` theo đối tượng email.

### 6.2. Thẻ nổi / thẻ chìm

Cổng (`catalog.shape_room`) quyết định:

| Điều kiện | Thẻ | Chú thích |
|---|---|---|
| Phòng không trả 200 | Chìm | *Phòng chưa mở* |
| Bạn là admin yaml của phòng | Nổi, badge **Quản lý** | mọi mảng |
| Không admin, còn ≥ 1 mảng `allowed` | Nổi | |
| Online nhưng không mảng phù hợp | Chìm | *Chưa có mảng cho sinh viên* / *…chuyên viên* / *Không phải phòng bạn quản lý* |

Thẻ chìm **không bấm được**. Cổng không phát ticket. Người vừa admin một phòng vừa `@uel.edu.vn`: phòng mình quản lý nổi; phòng khác vẫn nổi nếu có mảng `staff`/`both`.

Sảnh hiện tại bấm **cả phòng** (không chọn chip mảng). API `POST /api/enter` vẫn nhận `module` tùy chọn.

---

## 7. Luồng B — Bấm «Vào phòng»: ticket SSO

Đây là phần nối **hai host**. Cookie cổng không đi theo.

### 7.1. Cổng phát ticket

`POST /api/enter` `{ "id": "hc" }` (cookie `uel_portal` bắt buộc).

1. Kiểm `id` có trong `portal/configs/rooms.yaml`.
2. Preview **lại đúng một phòng** (tránh thẻ nổi lúc nãy, giờ phòng down / mất quyền).
3. Không `active` → 403 kèm `note`.
4. Nếu có `module`: mã phải nằm mảng `allowed` của preview.
5. Ký ticket SSO:

| Trường JWT | Ý nghĩa |
|---|---|
| `typ` | `uel_portal_sso` — **không** dùng nhầm ticket preview |
| `email`, `sub` | người đang login cổng |
| `aud` | `id` phòng (`hc`, `pdt`, …) — phòng khác giải fail |
| `jti` | UUID, dùng **một lần** |
| `module` | có nếu chọn mảng |
| `exp` | **60 giây** |

Ký bằng **cùng** `PORTAL_SSO_SECRET`.

Trả JSON, không redirect server-side:

```json
{ "url": "https://uel-troly-hc.n2nai.io/api/auth/sso?ticket=<JWT>" }
```

UI: `window.location.assign(url)` — trình duyệt **rời cổng**, sang host phòng. Ticket chỉ nằm trên URL lúc chuyển.

### 7.2. Phòng đổi ticket thành cookie

`GET /api/auth/sso?ticket=` — `starter/chatbot-api/app/api/routes/auth.py`.

Mọi lỗi (thiếu secret, Mongo down, JWT hỏng, hết hạn, sai phòng, dùng lại, email không được vào) → **302 `/dang-nhap`**, không set cookie. Không trả JSON lỗi — người dùng thấy trang login phòng.

Bước thành công:

```text
1. Giải JWT bằng PORTAL_SSO_SECRET, aud = DEPARTMENT_ID phòng này, typ = uel_portal_sso
2. Ghi jti vào Mongo collection sso_tickets (_id = jti)
   - đã có → từ chối (F5 URL ticket không vào lại)
3. can_login(email) như Google trực tiếp trên phòng
4. upsert users (sub, email)
5. Tạo session Mongo (sid UUID, expires_at)
6. Ký JWT phiên phòng (JWT_SECRET phòng) → cookie uel_session
7. 302 tới trang trong phòng, URL đích KHÔNG còn ticket
```

Đích 302:

| Ticket | Redirect |
|---|---|
| Không `module` | `/` → SPA: admin → `/quan-ly/nap-tri-thuc`; người hỏi → `/bot/chu-de-1` |
| Có `module` | `/bot/chu-de-1?module=<mã>` |

Sau 302, SPA `AuthGate` gọi `GET /api/auth/me` — cookie vừa set đi theo (cùng host) → đã login.

`jti` một lần: `starter/chatbot-api/app/repositories/sso_tickets.py` — insert `_id`; trùng `DuplicateKeyError` → false.

---

## 8. Luồng C — Google thẳng trên chatbot (không qua cổng)

Mở `https://uel-troly-<mã>.n2nai.io` → `AuthGate` thấy chưa cookie → `LoginPage` → GIS → `POST /api/auth/google` **của phòng**.

Cùng Client ID, origin phải là host phòng.

Sau khi verify Google, phòng:

1. `can_login` — không thì 403.
2. `resolve_role` / `resolve_audience`.
3. `upsert_google_user` + `create_session` Mongo.
4. Cookie `uel_session` (giống sau SSO).

Không đụng cổng, không ticket. Hai cửa (SSO cổng và Google phòng) ra **cùng loại phiên phòng**.

P. Mẫu chỉ có cửa này (không trên sảnh).

---

## 9. Backend phòng: phiên, role, audience

### 9.1. Cookie `uel_session`

Giống cổng về cờ bảo mật; khác tên và secret.

JWT phòng (`encode_session_jwt`):

| Trường | Ý nghĩa |
|---|---|
| `sub` | Google sub |
| `email` | |
| `role` | lúc login (`member` hoặc `department_admin`) |
| `department_id` | mã phòng server, **không** lấy từ client |
| `sid` | UUID phiên, khớp Mongo |
| `iat` / `exp` | 8 giờ |

Không có claim `aud` kiểu cổng. Phòng tin `department_id` trong token **phải trùng** `DEPARTMENT_ID` process đang chạy — cookie phòng HC không dùng được trên PDT dù copy được.

### 9.2. Mỗi request: `optional_user` / `require_user`

`starter/chatbot-api/app/api/dependencies.py`:

```text
Có cookie uel_session?
    │ không → chưa login
Giải JWT bằng JWT_SECRET phòng (sai / hết hạn → chưa login)
    │
department_id trong JWT == phòng này?
    │ không → chưa login
Mongo sessions: sid còn, chưa revoked, chưa hết hạn?
    │ không → chưa login
can_login(email) vẫn đúng với yaml admins hiện tại?
    │ không → chưa login
resolve_role lại từ yaml (KHÔNG tin role trong JWT)
    │
Trả user: sub, email, role, audience, department_id, sid
```

Điểm quan trọng: **role tính lại mỗi request**. Đưa email ra khỏi `admins` yaml thì lần gọi API sau mất quyền admin, dù JWT cũ còn ghi `department_admin`. Logout: `revoked=true` trên Mongo → cookie còn cũng 401.

`require_user` → 401 *Cần đăng nhập Google*.  
`require_admin` → thêm 403 *Chỉ quản trị phòng* nếu không phải `department_admin`.

### 9.3. Audience (đối tượng) ≠ role (quyền)

| | `audience` | `role` |
|---|---|---|
| Lấy từ | **đuôi email** | danh sách `admins` trong `department.yaml` / Mongo |
| `student` | `@st.uel.edu.vn` | — |
| `staff` | `@uel.edu.vn` | — |
| `other` | Gmail / khác | — |
| `member` | — | không nằm `admins` (hoặc SV trong admins mà không `allow_non_uel_admin`) |
| `department_admin` | — | email trong `admins` **và** (`@uel.edu.vn` hoặc `allow_non_uel_admin: true`) |

`can_login` trên phòng: admin yaml **hoặc** audience `student`/`staff`. Email lạ không vào.

`allow_non_uel_admin: true` (nhiều phòng đang bật): Gmail trong `admins` được admin. Starter demo dùng cho `legiavan0210@gmail.com`.

Mảng hỏi (`visible_to` trên module): `student` / `staff` / `both`.

| Người | Mảng thấy |
|---|---|
| Sinh viên | `student` + `both` |
| Chuyên viên | `staff` + `both` |
| Admin phòng | **mọi** mảng |

Lọc ở `department_for_user` — API chat/modules chỉ trả mảng được phép. Không lọc từng dòng Excel trong mảng.

Frontend `AuthGate` cũng chặn: chỉ vào app khi `department_admin` hoặc `audience` student/staff. Role **hiển thị** lấy từ `/api/auth/me` (server), không tin localStorage.

### 9.4. Sau login, SPA đi đâu?

`starter/chatbot-web/src/App.jsx`:

- Admin, URL không có `?module=` → `/quan-ly/nap-tri-thuc`
- Còn lại / có module → chat `/bot/chu-de-1`
- Member vào `/quan-ly` → `ProtectedRoute` đẩy về chat
- Nút **Về cổng** = link `https://uel-troly.n2nai.io/` — **không** mang cookie phòng

---

## 10. Hai cookie, ba secret — đừng nhầm

| Secret | Ở đâu | Việc | Trùng nhau? |
|---|---|---|---|
| `JWT_SECRET` cổng | `portal/.env` | Ký cookie `uel_portal` | Riêng cổng |
| `JWT_SECRET` từng phòng | `.env` từng thư mục phòng | Ký cookie `uel_session` | **Mỗi phòng một chuỗi** |
| `PORTAL_SSO_SECRET` | cổng **và** cả 8 `.env` phòng | Ticket preview + ticket vào phòng | **Một chuỗi**, phải giống hết |
| `GOOGLE_CLIENT_ID` | cổng + phòng | Verify ID token + vẽ nút GIS | Cùng Client ID được |

Lệch `PORTAL_SSO_SECRET` trên một phòng → preview fail → sảnh *Phòng chưa mở*. Login Google thẳng trên phòng vẫn chạy (không cần secret này).

Sinh secret ≥ 32 byte, không dùng `change-me`. App từ chối secret yếu lúc start (`require_strong_jwt_secret`).

---

## 11. Backend bảo vệ API chatbot thế nào?

Hai lớp, **cả hai** (Origin không thay cookie):

```text
POST/PUT/DELETE /api
        │
        ▼
Origin (hoặc Referer) ∈ allowlist?
        │ không → 403 Origin không hợp lệ
        ▼
Cookie uel_session hợp lệ?
        │ không → 401
        ▼
member → chat / modules
admin yaml → thêm /api/admin
```

### 11.1. Lớp Origin

`OriginGuardMiddleware` — chỉ chặn method đổi dữ liệu trên `/api`. GET không cần Origin (health, `/me`, SSO, preview).

Allowlist (`origins.py`): localhost:8000 / 5173, `https://{domain}` từ `department.yaml`, `N2NAI_HOST`, CSV `CORS_ORIGINS`. Production `COOKIE_SECURE=true` thì không thêm `http://`.

curl / Postman không Origin → 403. Đây **không** chặn người đã login giả Origin đúng rồi gọi API (tem Origin chặn gọi đại từ site lạ, không chặn chiếm phiên).

### 11.2. Endpoint và auth

| Endpoint | Origin | Auth |
|---|---|---|
| `GET /health/*` | không | công khai |
| `GET /api/auth/config` | không | công khai (Client ID) |
| `GET /api/auth/me` | không | cookie tùy chọn |
| `POST /api/auth/google` | có | ID token Google |
| `POST /api/auth/logout` | có | cookie |
| `GET /api/auth/sso` | không | ticket một lần |
| `GET /api/portal/catalog` | không | công khai (mảng + `visible_to`) |
| `GET /api/portal/preview` | không | Bearer ticket cổng |
| `GET /api/modules` | không | login |
| `GET /api/chat/modes` | không | login |
| `POST /api/chat/stream` | có | login + hạn mức (phút / token ngày) |
| `/api/admin` GET | không | admin |
| `/api/admin` POST/PUT | có | admin |
| `/docs` | — | 404 mặc định |

Cổng: `POST /api/auth/google`, `/logout`, `GET /api/rooms`, `POST /api/enter`. CORS cổng chỉ localhost:5173 (dev Vite); production cùng origin nên không cần CORS rộng.

Frontend chatbot gửi cookie (`withCredentials: true`). Có sẵn chỗ Bearer in-memory (`session.js`) nhưng **login thật không set** — phiên sống ở cookie HttpOnly.

---

## 12. Mongo trên phòng (cổng không có)

| Collection | Việc |
|---|---|
| `users` | `sub` Google + email, upsert lúc login |
| `sessions` | `sid`, hết hạn, `revoked` — nguồn sự thật phiên còn sống |
| `sso_tickets` | `_id` = `jti`, chống dùng lại ticket |

Logout phòng: `revoke_session(sid)` + xóa cookie. Cookie cổng **còn** — quay sảnh vẫn đang login cổng cho đến khi bấm Đăng xuất trên cổng.

Hết hạn: JWT `exp` **và** `sessions.expires_at`. Một bên hết là fail.

---

## 13. Sơ đồ tuần tự

### 13.1. Google trên cổng rồi vào phòng HC

```text
Trình duyệt          Google GIS         Cổng API              API phòng HC
     │                   │                  │                      │
     │  tải gsi/client   │                  │                      │
     │  GET /auth/config ─│────────────────>│  { google_client_id }│
     │<──────────────────│──────────────────│                      │
     │  initialize+nút   │                  │                      │
     │  chọn tài khoản ─>│                  │                      │
     │<── credential ────│                  │                      │
     │                   │                  │                      │
     │  POST /api/auth/google {id_token} ──>│                      │
     │                   │     verify_oauth2_token (Google JWKS)   │
     │                   │     can_enter_portal                    │
     │                   │     Set-Cookie: uel_portal              │
     │<─ 200 authenticated ─────────────────│                      │
     │                   │                  │                      │
     │  GET /api/rooms ────────────────────>│                      │
     │                   │                  │  8× GET /preview     │
     │                   │                  │  Bearer preview JWT ─>│
     │                   │                  │<─ is_admin, modules ─│
     │<─ rooms (nổi/chìm) ──────────────────│                      │
     │                   │                  │                      │
     │  POST /api/enter {id:hc} ───────────>│                      │
     │                   │                  │  preview lại HC ────>│
     │                   │                  │  ký SSO JWT 60s      │
     │<─ { url: .../api/auth/sso?ticket= } ─│                      │
     │                   │                  │                      │
     │  GET /api/auth/sso?ticket= ────────────────────────────────>│
     │                   │                  │     giải JWT, jti    │
     │                   │                  │     Mongo session    │
     │                   │                  │     Set-Cookie: uel_session
     │<─ 302 / ────────────────────────────────────────────────────│
     │  GET /  (kèm cookie phòng) ────────────────────────────────>│
     │  GET /api/auth/me ─────────────────────────────────────────>│
     │<─ authenticated, role, audience ────────────────────────────│
     │  admin → /quan-ly ; hỏi → /bot/chu-de-1                     │
```

### 13.2. Google thẳng trên phòng

```text
Trình duyệt                    Google                 API phòng
     │                           │                       │
     │  GIS nút (origin phòng)   │                       │
     │  credential ─────────────>│                       │
     │  POST /api/auth/google {id_token} ───────────────>│
     │                           │    verify + can_login │
     │                           │    Mongo users+sessions
     │<─ Set-Cookie uel_session ─────────────────────────│
     │  GET /api/auth/me ────────────────────────────────>│
```

---

## 14. Tám phòng trên sảnh

`portal/configs/rooms.yaml` — `id` phải trùng `DEPARTMENT_ID` / `department.yaml` của phòng.

| `id` | Thẻ | Host chatbot | URL nhận SSO |
|---|---|---|---|
| `hc` | P. HC | `uel-troly-hc.n2nai.io` | `…/api/auth/sso?ticket=` |
| `ctsv` | P. CTSV | `uel-troly-ctsv.n2nai.io` | |
| `pdt` | P. ĐT | `uel-troly-pdt.n2nai.io` | |
| `qtts` | P. QTTS | `uel-troly-qtts.n2nai.io` | |
| `vqt` | V. QT | `uel-troly-vqt.n2nai.io` | |
| `pns` | P. NS | `uel-troly-pns.n2nai.io` | |
| `khcn` | P. KHCN | `uel-troly-khcn.n2nai.io` | |
| `bdcl` | P. BĐCL | `uel-troly-bdcl.n2nai.io` | |

---

## 15. Việc hệ thống **cố ý không** làm

- Không mật khẩu, không form tự tạo user.
- Không access token Google lưu server — chỉ verify ID token lúc login rồi bỏ.
- Không cookie dùng chung `Domain=.n2nai.io` (một phòng bị XSS không lấy phiên 7 phòng kia + cổng).
- Không tin `role` / `department_id` từ frontend.
- Không dùng ticket preview để vào phòng (`typ` khác).
- Không giữ ticket trên URL sau khi đã vào (302 xóa query).
- Logout phòng không đăng xuất cổng, và ngược lại.

---

## 16. Lỗi thường gặp (đọc khi debug)

| Hiện tượng | Nguyên nhân thường gặp |
|---|---|
| Nút Google không hiện / không bấm được | Thiếu origin trên Google Cloud; chặn script `gsi/client`; chưa `GOOGLE_CLIENT_ID` |
| 401 `invalid Google ID token` | Sai Client ID, token hết hạn, clock server lệch |
| 403 cổng | Email không `@st.uel` / `@uel` / yaml / không phải admin phòng nào |
| 403 phòng | Email không `can_login` |
| Sảnh *Phòng chưa mở* | Phòng down, chưa / lệch `PORTAL_SSO_SECRET`, timeout 2,5s |
| Bấm phòng 403 | Preview lúc enter: mất mảng `allowed` / không còn admin |
| SSO xong lại `/dang-nhap` | Ticket > 60s, F5 lại URL (jti đã dùng), `aud` sai phòng, email không vào được |
| Google sảnh được, phòng fail | Thiếu origin host phòng trên Client ID |
| Vào phòng A, mở phòng B phải qua cổng | Đúng: mỗi host một `uel_session` |
| Login Google trên phòng, về cổng vẫn phải Google | Đúng: cookie `uel_portal` riêng |
| Đăng xuất phòng, cổng vẫn vào | Đúng: hai phiên độc lập |

---

## 17. Map sang file code

| Việc | File |
|---|---|
| GIS nút cổng | `portal/portal-web/src/App.jsx`, `index.html` |
| API client cổng | `portal/portal-web/src/api.js` |
| Google + sảnh + enter | `portal/portal-api/app/main.py` |
| JWT cổng, audience, ticket | `portal/portal-api/app/security.py` |
| Verify ID token (cổng) | `portal/portal-api/app/google.py` |
| 8 host | `portal/configs/rooms.yaml` |
| Gmail vào cổng | `portal/configs/admins.yaml` |
| Preview song song | `portal/portal-api/app/catalog.py` |
| GIS nút phòng | `starter/chatbot-web/src/pages/LoginPage.jsx` |
| AuthGate / Redux | `AuthGate.jsx`, `store/slices/authSlice.js` |
| Sau login đi đâu | `starter/chatbot-web/src/App.jsx` |
| Google + SSO + logout phòng | `starter/chatbot-api/app/api/routes/auth.py` |
| Verify ID token (phòng) | `starter/chatbot-api/app/services/auth_service.py` |
| Role, audience, JWT phòng, decode SSO | `starter/chatbot-api/app/core/security.py` |
| Mỗi request đọc cookie + Mongo | `starter/chatbot-api/app/api/dependencies.py` |
| Preview phòng | `starter/chatbot-api/app/api/routes/portal.py` |
| jti một lần | `starter/chatbot-api/app/repositories/sso_tickets.py` |
| Phiên Mongo | `starter/chatbot-api/app/repositories/sessions.py` |
| Origin | `starter/chatbot-api/app/core/origins.py`, `middleware.py` |
| Lọc mảng theo audience | `starter/chatbot-api/app/services/module_service.py` |
| Về cổng | `starter/chatbot-web/src/config/portalHome.js` |

Tám phòng (`phong-hanh-chinh/`, …) copy cùng bộ `auth.py` / `security.py` từ starter.

---

## 18. Checklist hiểu đúng

1. Google chỉ chứng minh **email + sub**. UEL tự quyết **được vào không**, **role**, **mảng**.
2. ID token sống vài phút, dùng một lần lúc login. Phiên thật là cookie 8 giờ do UEL ký.
3. Cổng và phòng là hai ứng dụng, hai cookie, hai `JWT_SECRET`.
4. `PORTAL_SSO_SECRET` là **cây cầu** ngắn (30s preview, 60s vào cửa), không phải phiên.
5. Backend phòng tin Mongo `sessions` + yaml `admins` tại thời điểm request, không tin JWT mãi mãi.
6. Origin chặn tool lạ; cookie HttpOnly + SameSite chặn JS / CSRF cơ bản. Người đã có cookie + Origin đúng vẫn gọi API được.
