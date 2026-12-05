# Mathematical & Market Conventions (`yubi_bonds`)

## 1. Day-Count Conventions (`DCF(a, b)`)
- **ACT/365F**: `days(a, b) / 365`
- **ACT/360**: `days(a, b) / 360`
- **30/360 US (Bond Basis)**: `(360*(Y2-Y1) + 30*(M2-M1) + (D2-D1)) / 360` with NASD end-of-February rules, `D1 = min(D1, 30)`, and if `D1 == 30` then `D2 = min(D2, 30)`.
- **30E/360 (Eurobond)**: `D1 = min(D1, 30)`, `D2 = min(D2, 30)`.
- **30E/360 ISDA**: `D1 = 30` if `a` is last day of month; `D2 = 30` if `b` is last day of month unless `b` is maturity date in February.
- **ACT/ACT ISDA**: Sum over calendar years of `days_in_year_segment / (365 or 366)`.
- **ACT/ACT ICMA**: `days(a, b) / (f * days(ref_start, ref_end))` for regular periods; quasi-coupon reference periods for stubs.

## 2. Business-Day Conventions (BDC)
- `Following`, `ModifiedFollowing` (default), `Preceding`, `ModifiedPreceding`, `Unadjusted`.
- Modified variants roll in the opposite direction if adjustment crosses a calendar month boundary.

## 3. Yield Conventions
- `PERIODIC` (ICMA street, default `f > 0`): `P = sum CF_k * (1 + y/f)^(-tau_k)`
- `ANNUAL_ACT365` (XIRR-style, default `f == 0`): `P = sum CF_k * (1 + y)^(-(p_k - S)/365)`
- `CONTINUOUS`: `P = sum CF_k * exp(-y * (p_k - S)/365)`
- `SIMPLE`: `P = CF / (1 + y * t)` for single remaining flow.
