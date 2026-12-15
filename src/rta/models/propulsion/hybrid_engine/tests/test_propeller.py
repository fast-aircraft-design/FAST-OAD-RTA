"""
Tests for the PropellerComponent.

This module tests the functionality of the PropellerComponent including power and thrust
calculations as well as the caching of "expensive" operations
"""

import logging

import fastoad.api as oad
import pytest
from stdatm import Atmosphere

from rta.models.propulsion.hybrid_engine.component_library.propeller import (
    LOW_SPEED_MACH_LIMIT,
    PropellerComponent,
)


@pytest.fixture
def propeller_component():
    # Extend the FlightPoint class with fields necessary for forward or backward computation.
    oad.FlightPoint.add_field(name="propeller_shaft_power", unit="W")
    oad.FlightPoint.add_field(name="propeller_power_rate", unit="unitless")

    propeller = PropellerComponent()
    propeller.input_parameters["data:propulsion:propeller:diameter"].value = 3.9
    propeller.input_parameters["data:propulsion:propeller:rated_power"].value = 2240.0e3

    # Return the object to the test, need to use yield for teardown of added field in the
    # FlightPoint class
    yield propeller

    # Remove fields added for the test
    oad.FlightPoint.remove_field(name="propeller_shaft_power")
    oad.FlightPoint.remove_field(name="propeller_power_rate")


def test_propeller_compute_single_point_backward(propeller_component):
    """Test single_point_backward() with a single FlightPoint."""

    atm = Atmosphere(altitude=1000.0, altitude_in_feet=False)
    atm.true_airspeed = 140.0  # In m/s

    fp = oad.FlightPoint()
    fp.thrust = 7000.0  # In N
    fp.true_airspeed = atm.true_airspeed
    fp.mach = atm.mach
    fp.altitude = 1000.0  # In m

    propeller_component.compute_single_point_backward(flight_point=fp)

    assert fp.propeller_shaft_power == pytest.approx(1109503.0, rel=1e-6)
    assert fp.propeller_power_rate == pytest.approx(0.495314, rel=1e-6)
    assert fp.propeller_efficiency == pytest.approx(0.883278, rel=1e-6)


def test_catch_warning_propeller_compute_single_point_backward(caplog, propeller_component):
    """Test single_point_backward() with a single FlightPoint."""

    atm = Atmosphere(altitude=1000.0, altitude_in_feet=False)
    atm.mach = LOW_SPEED_MACH_LIMIT * 0.75

    fp = oad.FlightPoint()
    fp.thrust = 7000.0  # In N
    fp.true_airspeed = atm.true_airspeed  # In m/s
    fp.mach = LOW_SPEED_MACH_LIMIT * 0.75
    fp.altitude = 1000.0  # In m

    with caplog.at_level(logging.DEBUG):
        propeller_component.compute_single_point_backward(flight_point=fp)

    assert (
        "Different model used for backward mode efficiency computation, expect discrepancies with "
        "forward mode." in caplog.text
    )

    assert fp.propeller_shaft_power == pytest.approx(432020.0, rel=1e-6)
    assert fp.propeller_power_rate == pytest.approx(0.192866, rel=1e-6)
    assert fp.propeller_efficiency == pytest.approx(0.817687, rel=1e-6)


def test_propeller_theoretical_efficiency_function(propeller_component):
    """Test _p_to_t() with a known value to check whether it returns 0."""

    atmosphere = Atmosphere(altitude=1000.0, altitude_in_feet=False)
    atmosphere.true_airspeed = 140.0

    assert propeller_component._p_to_t(
        7000.0,
        1109503.0,
        atmosphere.mach,
        atmosphere.get_altitude(altitude_in_feet=False),
        propeller_component.input_parameters["data:propulsion:propeller:diameter"].value,
        propeller_component.input_parameters["tuning:propulsion:propeller:k_efficiency"].value,
    ) == pytest.approx(0.0, abs=1e-6)


def test_propeller_thrust_from_shaft_power(propeller_component):
    """Test _propeller_thrust() at a high and low speed."""

    # For consistency with previous test to check that backward and forward efficiency are similar.
    # That being said, the forward function needs Mach instead of true airspeed
    propeller_shaft_power = 1109503.0  # In W
    true_airspeed_high_speed = 140.0  # In m/s
    altitude_high_speed = 1000.0  # In m

    atmosphere_high_speed = Atmosphere(altitude_high_speed, altitude_in_feet=False)
    atmosphere_high_speed.true_airspeed = true_airspeed_high_speed

    propeller_thrust, efficiency = propeller_component._propeller_thrust(
        propeller_shaft_power,
        atmosphere_high_speed.mach,
        altitude_high_speed,
        propeller_component.input_parameters["data:propulsion:propeller:diameter"].value,
        propeller_component.input_parameters["tuning:propulsion:propeller:k_efficiency"].value,
    )

    assert propeller_thrust == pytest.approx(7000.0, rel=1e-6)
    assert efficiency == pytest.approx(0.883278, rel=1e-6)

    mach_low_speed = LOW_SPEED_MACH_LIMIT * 0.75
    altitude_low_speed = 0.0

    propeller_thrust, efficiency = propeller_component._propeller_thrust(
        propeller_shaft_power,
        mach_low_speed,
        altitude_low_speed,
        propeller_component.input_parameters["data:propulsion:propeller:diameter"].value,
        propeller_component.input_parameters["tuning:propulsion:propeller:k_efficiency"].value,
    )

    assert propeller_thrust == pytest.approx(15961.44, rel=1e-6)
    assert efficiency == pytest.approx(0.734329, rel=1e-6)


def test_propeller_thrust_from_shaft_power_cache(propeller_component):
    """Test the cache from _propeller_thrust()."""

    propeller_shaft_power = 1109503.0  # In W
    true_airspeed_high_speed = 140.0  # In m/s
    altitude_high_speed = 1000.0  # In m

    atmosphere_high_speed = Atmosphere(altitude_high_speed, altitude_in_feet=False)
    atmosphere_high_speed.true_airspeed = true_airspeed_high_speed

    # Clears the cache at the beginning
    propeller_component._propeller_thrust.cache_clear()

    _, _ = propeller_component._propeller_thrust(
        propeller_shaft_power,
        atmosphere_high_speed.mach,
        altitude_high_speed,
        propeller_component.input_parameters["data:propulsion:propeller:diameter"].value,
        propeller_component.input_parameters["tuning:propulsion:propeller:k_efficiency"].value,
    )

    # This is a new point, so there should be no call to the cache and an actual comptation
    assert propeller_component._propeller_thrust.cache_info().misses == 1
    assert propeller_component._propeller_thrust.cache_info().hits == 0

    # Call the same points, now there should be a hit

    _, _ = propeller_component._propeller_thrust(
        propeller_shaft_power,
        atmosphere_high_speed.mach,
        altitude_high_speed,
        propeller_component.input_parameters["data:propulsion:propeller:diameter"].value,
        propeller_component.input_parameters["tuning:propulsion:propeller:k_efficiency"].value,
    )

    assert propeller_component._propeller_thrust.cache_info().hits == 1


def test_propeller_compute_single_point_forward(propeller_component):
    """Test single_point_backward() with a single FlightPoint."""

    altitude = 1000.0  # In m
    atmosphere = Atmosphere(altitude, altitude_in_feet=False)
    atmosphere.true_airspeed = 140.0  # In m/s

    fp = oad.FlightPoint()
    fp.propeller_shaft_power = 1109503.0  # In W
    fp.mach = atmosphere.mach
    fp.altitude = altitude

    propeller_component.compute_single_point_forward(flight_point=fp)

    assert fp.thrust == pytest.approx(7000.44, rel=1e-6)  # Small diff due to rounding in
    # the method
    assert fp.propeller_power_rate == pytest.approx(0.495314, rel=1e-6)
    assert fp.propeller_efficiency == pytest.approx(0.883276, rel=1e-6)
