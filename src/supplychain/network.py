"""Network geography and cost assumptions.

M5 anonymises its 10 stores to a state (CA_1 ... WI_3). To get realistic
freight distances each store is placed in a major metro area of its state.
DC and plant (supplier) sites are illustrative choices, not real Walmart
facilities. Every number here is an explicit, documented assumption so it
can be varied in sensitivity analysis.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Site:
    name: str
    city: str
    lat: float
    lon: float


CATEGORIES = ("FOODS", "HOBBIES", "HOUSEHOLD")

# Assumed store locations (one metro per M5 store id).
STORES = {
    "CA_1": Site("CA_1", "Los Angeles, CA", 34.05, -118.24),
    "CA_2": Site("CA_2", "San Diego, CA", 32.72, -117.16),
    "CA_3": Site("CA_3", "San Francisco, CA", 37.77, -122.42),
    "CA_4": Site("CA_4", "Sacramento, CA", 38.58, -121.49),
    "TX_1": Site("TX_1", "Houston, TX", 29.76, -95.37),
    "TX_2": Site("TX_2", "Dallas, TX", 32.78, -96.80),
    "TX_3": Site("TX_3", "San Antonio, TX", 29.42, -98.49),
    "WI_1": Site("WI_1", "Milwaukee, WI", 43.04, -87.91),
    "WI_2": Site("WI_2", "Madison, WI", 43.07, -89.40),
    "WI_3": Site("WI_3", "Green Bay, WI", 44.51, -88.01),
}

# Illustrative distribution centres, one per regional cluster.
DCS = {
    "DC_WEST": Site("DC_WEST", "Bakersfield, CA", 35.37, -119.02),
    "DC_SOUTH": Site("DC_SOUTH", "Waco, TX", 31.55, -97.15),
    "DC_NORTH": Site("DC_NORTH", "Janesville, WI", 42.68, -89.02),
}

# Illustrative supplier plants.
PLANTS = {
    "PLANT_RENO": Site("PLANT_RENO", "Reno, NV", 39.53, -119.81),
    "PLANT_MEMPHIS": Site("PLANT_MEMPHIS", "Memphis, TN", 35.15, -90.05),
    "PLANT_COLUMBUS": Site("PLANT_COLUMBUS", "Columbus, OH", 39.96, -83.00),
}


def haversine_miles(a: Site, b: Site) -> float:
    """Great-circle distance in statute miles."""
    r = 3958.8
    p1, p2 = np.radians(a.lat), np.radians(b.lat)
    dp, dl = p2 - p1, np.radians(b.lon - a.lon)
    h = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return float(2 * r * np.arcsin(np.sqrt(h)))


def distance_matrix(origins: list[Site], destinations: list[Site]) -> np.ndarray:
    return np.array([[haversine_miles(o, d) for d in destinations] for o in origins])


@dataclass
class CostAssumptions:
    """Unit economics. Money in US dollars, quantities in M5 sales units."""

    # Full-truckload cost per mile. ATRI's "Operational Costs of Trucking"
    # (2024 edition, 2023 data) reports an average marginal cost of about $2.27/mile.
    truck_cost_per_mile: float = 2.27
    # Road distance is longer than great-circle distance; ~1.2 is a common circuity factor.
    circuity: float = 1.2
    # Units per full truck, by category (assumption: ~26 pallets of mixed retail goods).
    units_per_truck: dict[str, float] = field(
        default_factory=lambda: {"FOODS": 5000.0, "HOBBIES": 4000.0, "HOUSEHOLD": 4000.0}
    )
    # Average shelf price per unit, used when M5 price data is not supplied.
    default_price: dict[str, float] = field(
        default_factory=lambda: {"FOODS": 3.2, "HOBBIES": 5.4, "HOUSEHOLD": 5.6}
    )
    production_cost_share: float = 0.55   # unit production cost as a share of price
    plant_cost_factor: dict[str, float] = field(
        default_factory=lambda: {"PLANT_RENO": 1.06, "PLANT_MEMPHIS": 0.95, "PLANT_COLUMBUS": 1.00}
    )
    plant_capacity_share: dict[str, float] = field(
        default_factory=lambda: {"PLANT_RENO": 0.30, "PLANT_MEMPHIS": 0.42, "PLANT_COLUMBUS": 0.28}
    )
    # Regular capacity as a multiple of average total weekly demand. Below the
    # peak-week demand, so capacity and overtime are sometimes binding.
    capacity_ratio: float = 1.05
    overtime_ratio: float = 0.15          # overtime available, as a share of regular capacity
    overtime_premium: float = 0.35        # extra cost per overtime unit, as a share of price
    annual_holding_rate: float = 0.25     # inventory carrying cost per year, share of unit cost
    # DC storage, in weeks of the average demand of the DC's natural region.
    storage_weeks: float = 2.0
    initial_inventory_weeks: float = 0.5
    # Lost-sale penalty per unit, as a multiple of price (lost revenue + goodwill).
    shortage_multiple: float = 1.5

    def freight_per_unit(self, miles: np.ndarray, category: str) -> np.ndarray:
        return self.truck_cost_per_mile * self.circuity * miles / self.units_per_truck[category]
