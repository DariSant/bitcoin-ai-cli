"""Validation comparison between a synthetic dataset and baseline BTC USDT-M statistics."""

import argparse
import json
from pathlib import Path
from typing import Any

from synthetic_data.builders import load_dataset
from synthetic_data.calibrate import measure_statistics
from synthetic_data.generate import PARAMS_FILE


def compare_dataset_to_baseline(dataset: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
    """Compare synthetic dataset statistics against baseline BTC target bounds."""
    stats = measure_statistics(
        dataset["candles_1m"],
        dataset.get("funding"),
        source=dataset.get("meta", {}).get("generator", "synthetic"),
        symbol=dataset.get("meta", {}).get("symbol", "BTC/USDT:USDT"),
        date_range=f"{dataset.get('meta', {}).get('start_utc', '')}..{dataset.get('meta', {}).get('end_utc', '')}",
    )
    targets = params["benchmark_targets"]

    checks = [
        {
            "metric": "1m Return Volatility (%)",
            "synthetic": f"{stats['vol_1m_pct']:.4f}%",
            "target": f"{targets['vol_1m_pct_min']:.2f}% – {targets['vol_1m_pct_max']:.2f}%",
            "status": "PASS" if targets["vol_1m_pct_min"] <= stats["vol_1m_pct"] <= targets["vol_1m_pct_max"] else "WARN",
        },
        {
            "metric": "15m Return Volatility (%)",
            "synthetic": f"{stats['vol_15m_pct']:.4f}%",
            "target": f"{targets['vol_15m_pct_min']:.2f}% – {targets['vol_15m_pct_max']:.2f}%",
            "status": "PASS" if targets["vol_15m_pct_min"] <= stats["vol_15m_pct"] <= targets["vol_15m_pct_max"] else "WARN",
        },
        {
            "metric": "4H Return Volatility (%)",
            "synthetic": f"{stats['vol_4h_pct']:.4f}%",
            "target": f"{targets['vol_4h_pct_min']:.2f}% – {targets['vol_4h_pct_max']:.2f}%",
            "status": "PASS" if targets["vol_4h_pct_min"] <= stats["vol_4h_pct"] <= targets["vol_4h_pct_max"] else "WARN",
        },
        {
            "metric": "Tail Fatness (Excess Kurtosis)",
            "synthetic": f"{stats['excess_kurtosis']:.2f}",
            "target": f">= {targets['excess_kurtosis_min']:.1f}",
            "status": "PASS" if stats["excess_kurtosis"] >= targets["excess_kurtosis_min"] else "WARN",
        },
        {
            "metric": "Volatility Clustering (|ret| AC1)",
            "synthetic": f"{stats['abs_ret_ac1']:.3f}",
            "target": f">= {targets['abs_ret_ac1_min']:.2f}",
            "status": "PASS" if stats["abs_ret_ac1"] >= targets["abs_ret_ac1_min"] else "WARN",
        },
        {
            "metric": "Volume-Move Correlation",
            "synthetic": f"{stats['vol_move_corr']:.3f}",
            "target": f">= {targets['vol_move_corr_min']:.2f}",
            "status": "PASS" if stats["vol_move_corr"] >= targets["vol_move_corr_min"] else "WARN",
        },
        {
            "metric": "UTC Diurnal Volume Peak/Trough",
            "synthetic": f"{stats['diurnal_ratio']:.2f}x",
            "target": f">= {targets['diurnal_ratio_min']:.2f}x",
            "status": "PASS" if stats["diurnal_ratio"] >= targets["diurnal_ratio_min"] else "WARN",
        },
        {
            "metric": "Median Wick Ratio (%)",
            "synthetic": f"{stats['median_wick_pct']:.4f}%",
            "target": f"{targets['wick_ratio_pct_min']:.2f}% – {targets['wick_ratio_pct_max']:.2f}%",
            "status": "PASS" if targets["wick_ratio_pct_min"] <= stats["median_wick_pct"] <= targets["wick_ratio_pct_max"] else "WARN",
        },
        {
            "metric": "8H Funding Mean / Std (bps)",
            "synthetic": f"{stats['funding_mean_bps']:+.2f} / {stats['funding_std_bps']:.2f} bps",
            "target": f"std <= {targets['funding_std_bps_max']:.1f} bps",
            "status": "PASS" if stats["funding_std_bps"] <= targets["funding_std_bps_max"] else "WARN",
        },
    ]
    all_passed = all(c["status"] == "PASS" for c in checks)
    return {"stats": stats, "checks": checks, "overall": "PASS" if all_passed else "WARN"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a synthetic dataset against baseline BTC parameters.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--params", type=Path, default=PARAMS_FILE)
    args = parser.parse_args()

    ds = load_dataset(args.dataset)
    params = json.loads(args.params.read_text(encoding="utf-8"))
    report = compare_dataset_to_baseline(ds, params)
    for row in report["checks"]:
        print(f"[{row['status']}] {row['metric']}: {row['synthetic']} (target {row['target']})")
    print(f"Overall validation: {report['overall']}")


if __name__ == "__main__":
    main()
