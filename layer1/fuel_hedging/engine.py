"""
FlightPnL v2.0 — Layer 1 | Fuel Hedging Engine
Instruments: Fixed Swap | Call Option | Zero-Cost Collar
Black-76 option pricing for call/collar legs.
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import math
import logging
from dataclasses import dataclass
from typing import Literal
from config.settings import HEDGING

logger = logging.getLogger(__name__)


@dataclass
class HedgeResult:
    instrument: str
    spot_price: float
    hedge_price: float
    hedge_ratio: float
    consumption_kg: float
    hedged_volume_kg: float
    unhedged_volume_kg: float
    gross_fuel_cost_usd: float
    hedged_cost_usd: float
    net_fuel_cost_usd: float
    hedge_pnl_usd: float        # positive = gain vs spot
    option_premium_usd: float
    breakeven_spot: float
    details: dict


class FuelHedgingEngine:
    """
    Computes effective fuel cost after hedging for a given flight consumption.

    Supports:
      - swap:        fixed price for hedged volume
      - call_option: cap upside, pay premium
      - collar:      buy call + sell put (zero-cost target)
    """

    def __init__(self, cfg=None):
        self.cfg = cfg or HEDGING

    def run(
        self,
        consumption_kg: float,
        spot_price: float,
        forward_price: float | None = None,
        instrument: str | None = None,
        hedge_ratio: float | None = None,
        tenor_months: int | None = None,
    ) -> HedgeResult:

        instrument  = instrument  or self.cfg.instrument
        hedge_ratio = hedge_ratio or self.cfg.hedge_ratio
        tenor       = tenor_months or self.cfg.tenor_months

        # Forward price: if not given, use simple cost-of-carry approximation
        if forward_price is None:
            forward_price = spot_price * math.exp(0.02 * tenor / 12)  # 2% risk-free rate

        hedged_vol   = consumption_kg * hedge_ratio
        unhedged_vol = consumption_kg - hedged_vol

        if instrument == "swap":
            return self._swap(consumption_kg, spot_price, forward_price,
                               hedged_vol, unhedged_vol)
        elif instrument == "call_option":
            return self._call_option(consumption_kg, spot_price, forward_price,
                                      hedged_vol, unhedged_vol, tenor)
        elif instrument == "collar":
            return self._collar(consumption_kg, spot_price, forward_price,
                                 hedged_vol, unhedged_vol, tenor)
        else:
            raise ValueError(f"Unknown instrument: {instrument}")

    # ─── SWAP ────────────────────────────────────────────────────────────────
    def _swap(self, total_kg, spot, fwd, hedged, unhedged) -> HedgeResult:
        hedge_price  = fwd  # locked at forward
        gross_cost   = total_kg * spot
        hedged_cost  = hedged   * hedge_price + unhedged * spot
        hedge_pnl    = gross_cost - hedged_cost   # gain if spot > fwd

        return HedgeResult(
            instrument="swap",
            spot_price=spot, hedge_price=hedge_price,
            hedge_ratio=self.cfg.hedge_ratio,
            consumption_kg=total_kg,
            hedged_volume_kg=hedged, unhedged_volume_kg=unhedged,
            gross_fuel_cost_usd=round(gross_cost, 2),
            hedged_cost_usd=round(hedged * hedge_price, 2),
            net_fuel_cost_usd=round(hedged_cost, 2),
            hedge_pnl_usd=round(hedge_pnl, 2),
            option_premium_usd=0.0,
            breakeven_spot=round(hedge_price, 4),
            details={"forward_price": fwd}
        )

    # ─── CALL OPTION (Black-76) ───────────────────────────────────────────────
    def _call_option(self, total_kg, spot, fwd, hedged, unhedged, tenor) -> HedgeResult:
        K      = fwd * (1 + self.cfg.strike_premium_usd)  # ATM forward strike
        T      = tenor / 12
        sigma  = self.cfg.volatility_annualised
        prem   = self._black76_call(fwd, K, T, sigma) * hedged

        # Effective cost: if spot > strike, pay strike; else pay spot; minus premium already paid
        if spot > K:
            hedged_outflow = hedged * K
        else:
            hedged_outflow = hedged * spot

        net = hedged_outflow + unhedged * spot + prem   # premium is sunk cost

        return HedgeResult(
            instrument="call_option",
            spot_price=spot, hedge_price=K,
            hedge_ratio=self.cfg.hedge_ratio,
            consumption_kg=total_kg,
            hedged_volume_kg=hedged, unhedged_volume_kg=unhedged,
            gross_fuel_cost_usd=round(total_kg * spot, 2),
            hedged_cost_usd=round(hedged_outflow, 2),
            net_fuel_cost_usd=round(net, 2),
            hedge_pnl_usd=round(total_kg * spot - net, 2),
            option_premium_usd=round(prem, 2),
            breakeven_spot=round(K + prem / hedged, 4),
            details={"strike": K, "sigma": sigma, "tenor_yr": T, "forward": fwd}
        )

    # ─── COLLAR ──────────────────────────────────────────────────────────────
    def _collar(self, total_kg, spot, fwd, hedged, unhedged, tenor) -> HedgeResult:
        cap_K   = self.cfg.collar_cap_usd * fwd / fwd * fwd   # cap = fwd × cap_ratio
        floor_K = self.cfg.collar_floor_usd * fwd / fwd * fwd
        T       = tenor / 12
        sigma   = self.cfg.volatility_annualised

        # buy cap (call), sell floor (put) — net premium ≈ 0 for zero-cost collar
        call_prem = self._black76_call(fwd, cap_K, T, sigma) * hedged
        put_prem  = self._black76_put(fwd, floor_K, T, sigma)  * hedged
        net_prem  = call_prem - put_prem  # near zero

        if spot > cap_K:
            effective = cap_K
        elif spot < floor_K:
            effective = floor_K
        else:
            effective = spot

        net = hedged * effective + unhedged * spot + net_prem

        return HedgeResult(
            instrument="collar",
            spot_price=spot, hedge_price=effective,
            hedge_ratio=self.cfg.hedge_ratio,
            consumption_kg=total_kg,
            hedged_volume_kg=hedged, unhedged_volume_kg=unhedged,
            gross_fuel_cost_usd=round(total_kg * spot, 2),
            hedged_cost_usd=round(hedged * effective, 2),
            net_fuel_cost_usd=round(net, 2),
            hedge_pnl_usd=round(total_kg * spot - net, 2),
            option_premium_usd=round(net_prem, 2),
            breakeven_spot=round(effective, 4),
            details={"cap": cap_K, "floor": floor_K, "net_premium": net_prem}
        )

    # ─── Black-76 option pricing ──────────────────────────────────────────────
    @staticmethod
    def _black76_call(F: float, K: float, T: float, sigma: float) -> float:
        if T <= 0 or sigma <= 0:
            return max(F - K, 0)
        d1 = (math.log(F / K) + 0.5 * sigma**2 * T) / (sigma * math.sqrt(T))
        d2 = d1 - sigma * math.sqrt(T)
        return F * FuelHedgingEngine._norm_cdf(d1) - K * FuelHedgingEngine._norm_cdf(d2)

    @staticmethod
    def _black76_put(F: float, K: float, T: float, sigma: float) -> float:
        if T <= 0 or sigma <= 0:
            return max(K - F, 0)
        d1 = (math.log(F / K) + 0.5 * sigma**2 * T) / (sigma * math.sqrt(T))
        d2 = d1 - sigma * math.sqrt(T)
        return K * FuelHedgingEngine._norm_cdf(-d2) - F * FuelHedgingEngine._norm_cdf(-d1)

    @staticmethod
    def _norm_cdf(x: float) -> float:
        return 0.5 * (1 + math.erf(x / math.sqrt(2)))
