"""
Unit tests — Layer 1 Cost Attribution Engine
Run: python -m unittest tests/unit/test_cost_attribution.py -v
"""
import sys, os, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from core.models import FlightInput
from layer1.cost_attribution.engine import CostAttributionEngine
from layer1.cost_attribution.pnl_orchestrator import PnLOrchestrator


class TestFuelPool(unittest.TestCase):

    def setUp(self):
        self.eng = CostAttributionEngine()

    def test_fuel_cost_positive(self):
        cb = self.eng.run(FlightInput())
        self.assertGreater(cb.fuel_cost_usd, 0)

    def test_fuel_cost_proportional_to_uplift(self):
        f1 = FlightInput(fuel_uplift_kg=10_000, fuel_price_usd_per_kg=0.82)
        f2 = FlightInput(fuel_uplift_kg=20_000, fuel_price_usd_per_kg=0.82)
        r = self.eng.run(f2).fuel_cost_usd / self.eng.run(f1).fuel_cost_usd
        self.assertAlmostEqual(r, 2.0, places=1)

    def test_hedge_saving_when_price_above_reference(self):
        cb = self.eng.run(FlightInput(fuel_price_usd_per_kg=1.20))
        self.assertGreater(cb.fuel_hedge_saving_usd, 0)

    def test_no_hedge_saving_at_reference_price(self):
        cb = self.eng.run(FlightInput(fuel_price_usd_per_kg=0.82))
        self.assertEqual(cb.fuel_hedge_saving_usd, 0.0)


class TestNavigationPool(unittest.TestCase):

    def setUp(self):
        self.eng = CostAttributionEngine()

    def test_nav_increases_with_distance(self):
        n1 = self.eng.run(FlightInput(distance_km=500)).navigation_cost_usd
        n2 = self.eng.run(FlightInput(distance_km=5_000)).navigation_cost_usd
        self.assertLess(n1, n2)


class TestEU261Pool(unittest.TestCase):

    def setUp(self):
        self.eng = CostAttributionEngine()

    def test_no_compensation_below_threshold(self):
        cb = self.eng.run(FlightInput(delay_minutes=120, delay_cause="TECH", region="EUROPE"))
        self.assertEqual(cb.eu261_liability_usd, 0.0)

    def test_compensation_above_threshold(self):
        cb = self.eng.run(FlightInput(
            delay_minutes=200, delay_cause="TECH",
            region="EUROPE", distance_km=1_200
        ))
        self.assertGreater(cb.eu261_liability_usd, 0)

    def test_wx_force_majeure_no_statutory_compensation(self):
        cb = self.eng.run(FlightInput(delay_minutes=300, delay_cause="WX", region="EUROPE"))
        # Only duty of care (meals), no statutory compensation per pax
        self.assertLess(cb.eu261_liability_usd, FlightInput().pax_boarded * 250)

    def test_non_europe_not_triggered(self):
        cb = self.eng.run(FlightInput(delay_minutes=300, delay_cause="OPS", region="NAMERICA"))
        self.assertEqual(cb.eu261_liability_usd, 0.0)

    def test_medium_haul_50pct_reduction_under_4hr(self):
        # 200 min delay (<240) on medium-haul (1500-3500km) → 50% reduction
        cb = self.eng.run(FlightInput(
            delay_minutes=200, delay_cause="OPS",
            region="EUROPE", distance_km=2_000,
            pax_boarded=100
        ))
        # Full would be €400 × 100 = €40,000; with reduction ≈ €20,000
        self.assertLess(cb.eu261_liability_usd, 25_000)


class TestWeibullMaintenance(unittest.TestCase):

    def setUp(self):
        self.eng = CostAttributionEngine()

    def test_maintenance_increases_with_age(self):
        # Weibull hazard (shape=2.1, scale=15k FH) peaks near the scale.
        # Compare infant-age vs mid-life where hazard is unambiguously higher.
        infant  = self.eng.run(FlightInput(airframe_flight_hours=1_000)).maintenance_cost_usd
        midlife = self.eng.run(FlightInput(airframe_flight_hours=10_000)).maintenance_cost_usd
        self.assertGreater(midlife, infant)

    def test_maintenance_always_positive(self):
        cb = self.eng.run(FlightInput())
        self.assertGreater(cb.maintenance_cost_usd, 0)


class TestCarbonPool(unittest.TestCase):

    def setUp(self):
        self.eng = CostAttributionEngine()

    def test_carbon_positive(self):
        self.assertGreater(self.eng.run(FlightInput()).carbon_cost_usd, 0)

    def test_eu_carbon_higher_than_corsia(self):
        eu   = self.eng.run(FlightInput(fuel_burnt_kg=10_000, region="EUROPE")).carbon_cost_usd
        intl = self.eng.run(FlightInput(fuel_burnt_kg=10_000, region="NAMERICA")).carbon_cost_usd
        self.assertGreater(eu, intl)


class TestPnLOrchestrator(unittest.TestCase):

    def setUp(self):
        self.orch = PnLOrchestrator()

    def test_profitable_flight(self):
        pnl = self.orch.run(FlightInput(pax_boarded=170, avg_fare_usd=200, ancillary_usd=5_000))
        self.assertGreater(pnl.ebit_usd, 0)

    def test_loss_flight(self):
        pnl = self.orch.run(FlightInput(pax_boarded=40, avg_fare_usd=80, ancillary_usd=500))
        self.assertLess(pnl.ebit_usd, 0)

    def test_rask_cask_positive(self):
        pnl = self.orch.run(FlightInput())
        self.assertGreater(pnl.rask_usd, 0)
        self.assertGreater(pnl.cask_usd, 0)

    def test_to_dict_has_all_sections(self):
        d = self.orch.run(FlightInput()).to_dict()
        for key in ("kpis", "costs", "revenue", "flight_id", "route"):
            self.assertIn(key, d)

    def test_loss_alert_generated(self):
        pnl = self.orch.run(FlightInput(pax_boarded=30, avg_fare_usd=60, ancillary_usd=100))
        self.assertTrue(any("LOSS" in a for a in pnl.alerts))

    def test_no_loss_alert_for_profitable(self):
        pnl = self.orch.run(FlightInput(pax_boarded=180, avg_fare_usd=250, ancillary_usd=9_000))
        self.assertFalse(any("LOSS" in a for a in pnl.alerts))

    def test_breakeven_lf_below_actual_when_profitable(self):
        pnl = self.orch.run(FlightInput(pax_boarded=170, avg_fare_usd=200, ancillary_usd=5_000))
        self.assertLess(pnl.breakeven_lf_pct, pnl.actual_lf_pct)

    def test_total_cost_equals_sum_of_pools(self):
        pnl = self.orch.run(FlightInput())
        cb = pnl.costs
        expected = (
            cb.fuel_cost_usd - cb.fuel_hedge_saving_usd
            + cb.navigation_cost_usd + cb.landing_fees_usd
            + cb.ground_handling_usd + cb.crew_cost_usd
            + cb.maintenance_cost_usd + cb.ownership_cost_usd
            + cb.catering_usd + cb.distribution_usd
            + cb.insurance_usd + cb.eu261_liability_usd
            + cb.delay_propagation_usd + cb.carbon_cost_usd
            - cb.cg_fuel_saving_usd - cb.tankering_saving_usd
        )
        self.assertAlmostEqual(cb.total_cost_usd, expected, places=2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
