import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy.optimize import brentq

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "silverbees_trades.csv")
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
os.makedirs(ASSETS_DIR, exist_ok=True)

POST_EXIT_LOW_DATE = pd.Timestamp("2026-11-27")
POST_EXIT_LOW_PRICE = 136.25

BG_COLOR = "#0D1117"
PANEL_COLOR = "#161B22"
GRID_COLOR = "#30363D"
TEXT_COLOR = "#E6EDF3"
MUTED_TEXT = "#8B949E"
SILVER_ACCENT = "#C9D1D9"
CYAN = "#58A6FF"
BLUE_MID = "#388BFD"
GREEN = "#3FB950"
AMBER = "#D29922"
PURPLE = "#BC8CFF"
RED = "#F85149"

plt.rcParams.update({
    "figure.facecolor": BG_COLOR,
    "axes.facecolor": PANEL_COLOR,
    "axes.edgecolor": GRID_COLOR,
    "axes.labelcolor": TEXT_COLOR,
    "xtick.color": MUTED_TEXT,
    "ytick.color": MUTED_TEXT,
    "text.color": TEXT_COLOR,
    "grid.color": GRID_COLOR,
    "grid.linestyle": "--",
    "grid.alpha": 0.45,
    "font.sans-serif": ["DejaVu Sans", "Arial"],
})


def fmt_inr(val, decimals=2):
    neg = val < 0
    val = abs(val)
    s = f"{val:.{decimals}f}"
    integer_part, dec_part = s.split(".") if decimals > 0 else (s, "")
    if len(integer_part) > 3:
        last3 = integer_part[-3:]
        rest = integer_part[:-3]
        parts = []
        while len(rest) > 2:
            parts.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            parts.append(rest)
        parts.reverse()
        integer_part = ",".join(parts) + "," + last3
    res = f"{integer_part}.{dec_part}" if decimals > 0 else integer_part
    return f"-₹{res}" if neg else f"₹{res}"


def calculate_xirr(cashflows, dates):
    t0 = min(dates)
    years = np.array([(d - t0).days / 365.0 for d in dates])
    cf = np.array(cashflows, dtype=float)
    def npv(rate):
        return np.sum(cf / ((1.0 + rate) ** years))
    return brentq(npv, -0.99, 20.0)


def main():
    df = pd.read_csv(DATA_PATH)
    df["buy_date"] = pd.to_datetime(df["buy_date"])
    df["sell_date"] = pd.to_datetime(df["sell_date"])
    df["roi_pct"] = (df["gross_pnl"] / df["buy_value"]) * 100

    total_units = int(df["buy_qty"].sum())
    total_invested = df["buy_value"].sum()
    total_exit_value = df["sell_value"].sum()
    total_pnl = df["gross_pnl"].sum()
    abs_roi = (total_pnl / total_invested) * 100
    multiple = total_exit_value / total_invested
    weighted_avg_buy = total_invested / total_units
    exit_price = df["avg_sell_price"].iloc[0]
    exit_date = df["sell_date"].iloc[0]
    cap_weighted_days = np.average(df["holding_days"], weights=df["buy_value"])

    cf_amounts = list(-df["buy_value"]) + [total_exit_value]
    cf_dates = list(df["buy_date"]) + [exit_date]
    xirr = calculate_xirr(cf_amounts, cf_dates) * 100

    ltcg_profit = df.loc[df["holding_days"] > 365, "gross_pnl"].sum()
    stcg_profit = df.loc[df["holding_days"] <= 365, "gross_pnl"].sum()
    ltcg_share = (ltcg_profit / total_pnl) * 100

    drawdown_pct = ((POST_EXIT_LOW_PRICE - exit_price) / exit_price) * 100
    drawdown_saved = (exit_price - POST_EXIT_LOW_PRICE) * total_units

    print("=" * 64)
    print("SILVERBEES (INF204KC1402) — CONTRARIAN CYCLE POST-MORTEM")
    print("=" * 64)
    print(f"Total Tranches            : {len(df)}")
    print(f"Total Units Traded        : {total_units:,}")
    print(f"Weighted Avg Buy Price    : ₹{weighted_avg_buy:,.2f}")
    print(f"Unified Exit Price        : ₹{exit_price:,.2f} (19-Jan-2026)")
    print(f"Total Capital Deployed    : {fmt_inr(total_invested)}")
    print(f"Total Realized Value      : {fmt_inr(total_exit_value)}")
    print(f"Gross Profit              : {fmt_inr(total_pnl)}")
    print(f"Absolute ROI              : +{abs_roi:.2f}% ({multiple:.2f}x)")
    print(f"Exact Portfolio XIRR      : {xirr:.2f}% p.a.")
    print(f"Capital-Weighted Duration : {cap_weighted_days:.1f} days ({cap_weighted_days/365:.2f} yrs)")
    print(f"LTCG Eligible Gains (>1yr): {fmt_inr(ltcg_profit)} ({ltcg_share:.1f}%)")
    print(f"STCG Gains (<=1yr)        : {fmt_inr(stcg_profit)} ({100-ltcg_share:.1f}%)")
    print(f"Post-Exit Low (Nov 2026)  : ₹{POST_EXIT_LOW_PRICE:.2f} ({drawdown_pct:.1f}% crash from exit)")
    print(f"Capital Protected vs Low  : {fmt_inr(drawdown_saved)}")
    print("=" * 64)

    sizes = (df["buy_value"] / df["buy_value"].max()) * 850 + 85
    phase_summary = df.groupby("phase", as_index=False)[["buy_value", "gross_pnl"]].sum()

    # =========================================================================
    # CHART 1: Full Cycle Map — Silent Accumulation -> Euphoria Exit -> Crash Low
    # =========================================================================
    fig, ax = plt.subplots(figsize=(12.8, 6.5), dpi=200)
    colors = [CYAN if d < pd.Timestamp("2024-06-01") else (AMBER if d < pd.Timestamp("2025-01-01") else PURPLE)
              for d in df["buy_date"]]

    # Plot buys
    ax.scatter(df["buy_date"], df["avg_buy_price"], s=sizes, c=colors, alpha=0.92,
               edgecolors=TEXT_COLOR, linewidth=1.2, zorder=4)

    # Plot euphoria exit & post-exit crash low
    ax.scatter([exit_date], [exit_price], s=420, c=GREEN, marker="*",
               edgecolors=TEXT_COLOR, linewidth=1.3, zorder=6,
               label="100% Exit into Euphoria: ₹298.00 (19-Jan-2026)")
    ax.scatter([POST_EXIT_LOW_DATE], [POST_EXIT_LOW_PRICE], s=220, c=RED, marker="v",
               edgecolors=TEXT_COLOR, linewidth=1.2, zorder=6,
               label="Subsequent Post-Crash Low: ₹136.25 (Zero Re-Entry)")

    # Dashed drawdown connector from exit to post-exit low
    ax.plot([exit_date, POST_EXIT_LOW_DATE], [exit_price, POST_EXIT_LOW_PRICE],
            color=RED, linestyle="--", linewidth=1.8, alpha=0.85, zorder=3)

    # Reference lines
    ax.axhline(weighted_avg_buy, color=SILVER_ACCENT, linestyle="--", linewidth=1.3,
               label=f"Weighted Avg Cost: ₹{weighted_avg_buy:.2f} (1,387 units)")
    ax.axhline(exit_price, color=GREEN, linestyle=":", linewidth=1.2, alpha=0.75)

    # Phase proxies
    ax.scatter([], [], s=90, c=CYAN, edgecolors=TEXT_COLOR, label="Silent Accumulation & SIP (Oct '23 – Mar '24)")
    ax.scatter([], [], s=90, c=AMBER, edgecolors=TEXT_COLOR, label="Contrarian Dip Sizing (Jun – Jul '24)")
    ax.scatter([], [], s=90, c=PURPLE, edgecolors=TEXT_COLOR, label="Final Momentum Dip Entry (Nov '25)")

    # Annotations
    ax.annotate("Silent Accumulation Zone\n577 units @ ₹70.45 avg\n(Zero retail attention)",
                xy=(pd.Timestamp("2024-01-12"), 70.13),
                xytext=(pd.Timestamp("2023-09-25"), 138),
                arrowprops=dict(arrowstyle="->", color=CYAN, lw=1.4),
                fontsize=9.2, fontweight="bold", color=CYAN,
                bbox=dict(boxstyle="round,pad=0.35", fc=BG_COLOR, ec=CYAN, alpha=0.92))

    ax.annotate("Herd Fear / Budget Dip\n501 units @ ₹84.79 (₹42.5K)\nConviction Core Size",
                xy=(pd.Timestamp("2024-07-23"), 84.79),
                xytext=(pd.Timestamp("2024-08-20"), 122),
                arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.4),
                fontsize=9.2, fontweight="bold", color=AMBER,
                bbox=dict(boxstyle="round,pad=0.35", fc=BG_COLOR, ec=AMBER, alpha=0.92))

    ax.annotate("Last Momentum Dip\n189u @ ₹149.10 -> ₹298.00\n~100% Return in 63 Days (2x)",
                xy=(pd.Timestamp("2025-11-17"), 149.10),
                xytext=(pd.Timestamp("2024-11-10"), 208),
                arrowprops=dict(arrowstyle="->", color=PURPLE, lw=1.5),
                fontsize=9.3, fontweight="bold", color=PURPLE,
                bbox=dict(boxstyle="round,pad=0.35", fc=BG_COLOR, ec=PURPLE, alpha=0.92))

    ax.annotate(f"PUBLIC EUPHORIA EXIT\n19-Jan-2026 @ ₹298.00\n+{abs_roi:.1f}% ROI (3.41x)",
                xy=(exit_date, exit_price),
                xytext=(pd.Timestamp("2025-07-01"), 306),
                arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.6),
                fontsize=9.8, fontweight="bold", color=GREEN,
                bbox=dict(boxstyle="round,pad=0.38", fc=BG_COLOR, ec=GREEN, alpha=0.95))

    ax.annotate(f"-54.3% Post-Exit Drawdown\nLow: ₹136.25 (Nov '26)\n{fmt_inr(drawdown_saved, 0)} Protected • Zero Re-Entry",
                xy=(POST_EXIT_LOW_DATE, POST_EXIT_LOW_PRICE),
                xytext=(pd.Timestamp("2026-03-01"), 172),
                arrowprops=dict(arrowstyle="->", color=RED, lw=1.5),
                fontsize=9.2, fontweight="bold", color=RED,
                bbox=dict(boxstyle="round,pad=0.35", fc=BG_COLOR, ec=RED, alpha=0.92))

    ax.set_title("SILVERBEES Behavioral Cycle Map: Stealth Entry → Euphoria Exit (₹298) → Crash Avoidance (₹136.25)",
                 fontsize=13, fontweight="bold", pad=14)
    ax.set_ylabel("ETF Price (INR ₹)", fontsize=11)
    ax.set_xlabel("Date  (Bubble Size = Capital Deployed)", fontsize=11)
    ax.set_xlim(pd.Timestamp("2023-08-15"), pd.Timestamp("2027-01-15"))
    ax.set_ylim(45, 355)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    ax.grid(True)
    ax.legend(loc="upper left", facecolor=BG_COLOR, edgecolor=GRID_COLOR, fontsize=8.6)
    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, "01_accumulation_vs_exit.png"))
    plt.close()

    # =========================================================================
    # CHART 2: Realized Gross P&L by Tranche
    # =========================================================================
    fig, ax = plt.subplots(figsize=(11.8, 7.2), dpi=200)
    labels = df["buy_date"].dt.strftime("%d-%b-%Y") + "  (" + df["buy_qty"].astype(int).astype(str) + "u)"
    bar_colors = [AMBER if d in [pd.Timestamp("2024-06-26"), pd.Timestamp("2024-07-23"), pd.Timestamp("2024-07-25")]
                  else (PURPLE if d == pd.Timestamp("2025-11-17") else CYAN)
                  for d in df["buy_date"]]
    bars = ax.barh(labels, df["gross_pnl"], color=bar_colors, edgecolor=BG_COLOR, height=0.72)
    ax.invert_yaxis()
    for bar, roi in zip(bars, df["roi_pct"]):
        w = bar.get_width()
        ax.text(w + 1400, bar.get_y() + bar.get_height() / 2,
                f"{fmt_inr(w, 0)}  (+{roi:.0f}%)", va="center", fontsize=8.8, color=TEXT_COLOR)
    ax.set_title(f"Realized Gross Profit & ROI per Tranche @ ₹298 Exit (Total: {fmt_inr(total_pnl, 0)})",
                 fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Gross Profit (INR ₹)", fontsize=11)
    ax.set_xlim(0, 140000)
    ax.grid(True, axis="x")
    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, "02_tranche_pnl_waterfall.png"))
    plt.close()

    # =========================================================================
    # CHART 3: Phase Allocation (Capital vs Profit Share)
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.7), dpi=200)
    palette = [CYAN, BLUE_MID, AMBER, PURPLE]
    for ax, col, title in zip(
        axes,
        ["buy_value", "gross_pnl"],
        [f"Capital Deployed ({fmt_inr(total_invested, 0)})", f"Gross Profit Generated ({fmt_inr(total_pnl, 0)})"]
    ):
        ax.pie(
            phase_summary[col],
            autopct="%1.1f%%",
            startangle=140,
            colors=palette,
            pctdistance=0.77,
            wedgeprops=dict(width=0.44, edgecolor=BG_COLOR, linewidth=2),
            textprops=dict(color=TEXT_COLOR, fontweight="bold", fontsize=9.8),
        )
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
    fig.legend(phase_summary["phase"], loc="lower center", ncol=2, frameon=False, fontsize=9.4)
    fig.suptitle("Behavioral Phase Attribution: Early Contrarian Sizing vs. Momentum Sprint",
                 fontsize=13.2, fontweight="bold", y=0.97)
    plt.tight_layout(rect=[0, 0.09, 1, 0.92])
    plt.savefig(os.path.join(ASSETS_DIR, "03_phase_allocation.png"))
    plt.close()

    # =========================================================================
    # CHART 4: Holding Period vs Absolute Return (Tax Efficiency Frontier)
    # =========================================================================
    fig, ax = plt.subplots(figsize=(11, 5.8), dpi=200)
    tax_colors = [GREEN if d > 365 else PURPLE for d in df["holding_days"]]
    ax.scatter(df["holding_days"], df["roi_pct"], s=sizes, c=tax_colors, alpha=0.92,
               edgecolors=TEXT_COLOR, linewidth=1.1, zorder=4)
    ax.axvline(365, color=AMBER, linestyle="--", linewidth=1.7,
               label="365-Day LTCG Threshold (12.5% Flat Tax)")

    ax.text(400, 125, f"LTCG Zone (>12 Months)\n16 of 17 Tranches\n{ltcg_share:.1f}% of Total Profit ({fmt_inr(ltcg_profit, 0)})",
            color=GREEN, fontsize=9.8, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.4", fc=BG_COLOR, ec=GREEN, alpha=0.92))

    ax.text(30, 175, f"STCG Tactical Sprint\n63 Days (Nov '25 -> Jan '26)\n₹149.10 -> ₹298.00 (~100% / 2x)\nProfit: {fmt_inr(stcg_profit, 0)}",
            color=PURPLE, fontsize=9.3, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.4", fc=BG_COLOR, ec=PURPLE, alpha=0.92))

    ax.set_title("Holding Period vs. Tranche Return — Patience & Indian Tax Efficiency",
                 fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Holding Period (Days)", fontsize=11)
    ax.set_ylabel("Tranche Absolute Return (%)", fontsize=11)
    ax.set_xlim(0, 910)
    ax.set_ylim(50, 385)
    ax.grid(True)
    ax.legend(loc="lower right", facecolor=BG_COLOR, edgecolor=GRID_COLOR, fontsize=9.5)
    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, "04_holding_period_vs_roi.png"))
    plt.close()


if __name__ == "__main__":
    main()
