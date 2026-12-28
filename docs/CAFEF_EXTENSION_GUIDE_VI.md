# Hướng Dẫn Sử Dụng CafeF AI Digest Extension & Đẩy Thông Báo Về Điện Thoại

Tiện ích mở rộng **CafeF AI Digest (Manifest V3)** giúp giải quyết tình trạng quá tải thông báo từ CafeF bằng cách:
1. **Gom nhóm & rút gọn ý chính kiểu Apple Intelligence** theo từng mã ngân hàng HOSE (`VCB, BID, CTG, MBB, ACB, TCB, VPB`).
2. **Tự động đính kèm đề xuất đầu tư** từ Hội đồng Đa Tác Tử BM02 (`MUA / GIỮ / GIẢM TỶ TRỌNG`, điểm Judge, tỷ trọng & cảnh báo `Risk Veto`).
3. **Tóm tắt ngay bài viết đang đọc trên `cafef.vn` / `s.cafef.vn`** qua nút nổi góc dưới bên phải.
4. **Đẩy bản tóm tắt gọn về điện thoại iPhone / Android** qua **ntfy** (khuyên dùng, cài 30 giây) hoặc **Telegram Bot**.

> **Lưu ý nền tảng:** Trên iOS, Apple khóa sandbox nên extension bên thứ ba không thể đọc trực tiếp push notification gốc của app CafeF. Thay vào đó, backend Python tự thu thập đa nguồn (CafeF CBTT/RSS, Vietstock RSS, VnExpress RSS) và gửi bản tóm tắt gom nhóm gọn nhẹ về điện thoại qua `ntfy` / `Telegram`.

---

## Bước 1 — Khởi chạy Backend Python cục bộ

Tại thư mục dự án:
```powershell
.\.venv\Scripts\python.exe -m src.web.server --host 127.0.0.1 --port 8501 --auto-sync-minutes 30
```
*(Tất cả dữ liệu và tính năng tóm tắt `0-Token` hoạt động ngay cả khi chưa điền API key. Nếu đã điền `GEMINI_API_KEY` trong `.env`, chế độ **Hybrid AI** sẽ tự gọi Gemini cho các cụm tin ưu tiên cao và tự fallback về `0-Token` khi hết quota.)*

---

## Bước 2 — Cài Extension vào Chrome hoặc Microsoft Edge

1. Mở trình duyệt và truy cập:
   - **Chrome:** `chrome://extensions`
   - **Edge:** `edge://extensions`
2. Bật công tắc **Developer mode** (Chế độ dành cho nhà phát triển).
3. Nhấn **Load unpacked** (Tải tiện ích đã giải nén).
4. Chọn đúng thư mục:
   ```text
   extension/cafef-apple-digest
   ```
5. Ghim biểu tượng **CafeF AI Digest** lên thanh công cụ trình duyệt để xem badge số cụm tin quan trọng và mở thẻ tóm tắt kiểu Apple bất cứ lúc nào.

---

## Bước 3 — Nhận Thông Báo Tóm Tắt Trên Điện Thoại (iPhone / Android)

### Cách A: Qua ứng dụng `ntfy` (Nhanh nhất — 30 giây, không cần tạo Bot)
1. Cài app **ntfy** miễn phí trên App Store (iPhone) hoặc Google Play (Android).
2. Mở app, nhấn **+** → nhập 1 tên topic riêng khó đoán (ví dụ: `cafef-digest-tenban-2026`).
3. Trên **popup của Extension** (biểu tượng 📱) hoặc tại tab **Tin tức** của Web App (`http://127.0.0.1:8501/`):
   - Nhập đúng tên **ntfy Topic** đó.
   - Bật **Tự động gửi về ĐT khi có cụm tin mới sau auto-sync** (tùy chọn).
   - Nhấn **Lưu cấu hình** → nhấn **📱 Gửi về ĐT** để kiểm tra ngay!

### Cách B: Qua **Telegram Bot**
1. Nhắn tin cho `@BotFather` trên Telegram → gõ `/newbot` → lấy **Bot Token**.
2. Nhắn 1 tin bất kỳ cho bot vừa tạo, sau đó lấy **Chat ID** qua `@userinfobot`.
3. Điền **Telegram Bot Token** và **Telegram Chat ID** vào mục Cấu hình ĐT (trên Extension hoặc Web App) → nhấn **Lưu cấu hình** → **📱 Gửi về ĐT**.

> **Bảo mật:** Cấu hình đẩy thông báo được lưu cục bộ tại `data/live/mobile_push_config.json` (đã nằm trong `.gitignore`), **không bao giờ** bị đẩy lên GitHub. Token Telegram cũng luôn được che ẩn khi API trả về giao diện.

---

## Chế độ Tóm Tắt (`Hybrid AI` vs `0-Token` vs `AI Sâu`)
- **Hybrid AI (mặc định):** Miễn phí `0 token` cho các tin thường; chỉ gọi Gemini 1 batch siêu gọn (~250–450 token) khi có cụm tin `HIGH` priority. Tự động fallback nếu hết quota.
- **0-Token:** Hoàn toàn miễn phí, tức thì, dựa trên từ điển tài chính Việt Nam + điểm Multi-Agent BM02.
- **AI Sâu:** Luôn dùng Gemini để cô đọng văn phong kiểu Apple Intelligence cho các cụm tin đang xem (vẫn có SHA-256 disk cache).
