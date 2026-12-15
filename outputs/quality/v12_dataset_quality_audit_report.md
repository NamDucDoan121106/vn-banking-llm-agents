# V12 Dataset Quality Audit & Point-in-Time Validation Report

- **Thoi gian tao:** 2026-12-14 19:30:21
- **So luong ma co phieu:** 7 (VCB, BID, CTG, MBB, ACB, TCB, VPB)
- **Tong so phien giao dich:** 11,762 dong
- **So phien co du lieu BCTC Point-in-Time:** 2,844 dong
- **Kiem tra ro ri tuong lai (Look-ahead Leakage):** **100% ĐẠT (PASS)** - Khong co bat ky phien nao su dung BCTC truoc available_date.

## 1. Ket qua kiem tra Look-ahead theo tung ma
| Ticker | Tong phien | So phien co BCTC | Ngay BCTC dau tien | Ket qua kiem tra |
|---|---|---|---|---|
| VCB | 1681 | 414 | 2025-02-03 | **PASS_NO_LEAKAGE** |
| BID | 1681 | 405 | 2025-02-14 | **PASS_NO_LEAKAGE** |
| CTG | 1681 | 405 | 2025-02-14 | **PASS_NO_LEAKAGE** |
| MBB | 1681 | 405 | 2025-02-14 | **PASS_NO_LEAKAGE** |
| ACB | 1676 | 405 | 2025-02-14 | **PASS_NO_LEAKAGE** |
| TCB | 1681 | 405 | 2025-02-14 | **PASS_NO_LEAKAGE** |
| VPB | 1681 | 405 | 2025-02-14 | **PASS_NO_LEAKAGE** |

## 2. Thong ke cac dac trung ngan hang V12
- **ROA TTM trung binh:** 1.72%
- **ROE TTM trung binh:** 17.59%
- **NIM TTM trung binh:** 3.46%
- **Ty le Don bay tai chinh trung binh:** 11.29x
- **Ty le LDR Proxy trung binh:** 96.95%

## 3. Ket luan & Khuyen nghi cho Mo hinh ML / LLM
1. Du lieu BCTC hop nhat va chi so ngan hang da san sang cho qua trinh backtest Walk-Forward va mo hinh LLM.
2. Voi cac phien truoc ngay BCTC dau tien (giai doan 2020-2024), mo hinh ML co the su dung phuong phap imputation theo trung vi nganh hoac Missing Indicator de van huan luyen duoc tren toan bo lich su 5 nam.
3. Cac file dau ra da duoc luu tru day du tai:
   - `C:\Users\USER\Downloads\28102026\data\research\banking_features_pit_final_v12.parquet`
   - `C:\Users\USER\Downloads\28102026\data\research\market_fundamental_merged_v12.parquet`
