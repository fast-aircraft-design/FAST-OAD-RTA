"""
Propeller component implementation using AbstractPropulsiveComponent.

This module provides a propeller component which computes efficiencies based on the Actuator Disk
Theory
"""
#  This file is part of FAST-OAD : A framework for rapid Overall Aircraft Design
#  Copyright (C) 2026 ONERA & ISAE-SUPAERO
#  FAST is free software: you can redistribute it and/or modify
#  it under the terms of the GNU General Public License as published by
#  the Free Software Foundation, either version 3 of the License, or
#  (at your option) any later version.
#  This program is distributed in the hope that it will be useful,
#  but WITHOUT ANY WARRANTY; without even the implied warranty of
#  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#  GNU General Public License for more details.
#  You should have received a copy of the GNU General Public License
#  along with this program.  If not, see <https://www.gnu.org/licenses/>.

import logging
from dataclasses import dataclass
from functools import lru_cache
from typing import ClassVar

import numpy as np
from fastoad._utils.arrays import scalarize
from fastoad.model_base.flight_point import FlightPoint, _FieldDescriptor
from fastoad.openmdao.variables import Variable, VariableList
from scipy import constants
from scipy.optimize import fsolve
from stdatm import Atmosphere

from rta.models.propulsion.component_base import AbstractPropulsiveComponent

INPUT_PARAMETERS = VariableList(
    [
        Variable(
            "data:propulsion:propeller:diameter",
            val=np.nan,
            units="m",
            desc="Propeller diameter",
        ),
        Variable(
            "data:propulsion:propeller:rated_power",
            val=np.nan,
            units="W",
            desc="Propeller maximum power",
        ),
        Variable(
            "tuning:propulsion:propeller:k_efficiency",
            val=1.0,
            units="unitless",
            desc="Propeller efficiency tuning factor",
        ),
    ]
)

INPUT_FIELDS = {
    "thrust": _FieldDescriptor(unit="N"),
    "true_airspeed": _FieldDescriptor(unit="m/s"),
    "altitude": _FieldDescriptor(unit="m"),
}

OUTPUT_FIELDS = {
    "propeller_shaft_power": _FieldDescriptor(unit="W", is_cumulative=False),
    "propeller_power_rate": _FieldDescriptor(unit="unitless", is_cumulative=False),
    "propeller_efficiency": _FieldDescriptor(
        unit="unitless", is_cumulative=False
    ),  # Essentially for post-processing
}

LOWEST_SAFE_TAS = 0.1
K_CORR = 0.895
INITIAL_EFFICIENCY_GUESS = 0.8
LOW_SPEED_MACH_LIMIT = 0.2

_LOGGER = logging.getLogger(__file__)


@dataclass
class PropellerComponent(AbstractPropulsiveComponent):
    """
    Component for propeller power and thrust calculations.

    This component computes the power and thrust based on the airspeed and based on efficiencies
    computed with the Actuator Disk Theory.

    input_parameters:
        - data:propulsion:propeller:diameter: propeller diameter [m]
        - data:propulsion:propeller:rated_power: propeller maximum shaft power [W]
        - tuning:propulsion:propeller:k_efficiency: tuning factor for the efficiency computations
        [-]

    FlightPoint input fields:
        - thrust: thrust required [N]
        - true_airspeed: aircraft true airspeed [m/s]
        - altitude: aircraft altitude [m]

    FlightPoint output fields:
        - propeller_shaft_power: input shaft power [W]
        - propeller_power_rate: propeller shaft power rate [W]
        - propeller_efficiency: propeller efficiency [0-1]
    """

    name = "PropellerComponent"

    _input_parameters: ClassVar[list] = INPUT_PARAMETERS

    # Dictionary of FlightPoint fields required as input (field_name: unit)
    _input_fields: ClassVar[dict] = INPUT_FIELDS

    # Dictionary of FlightPoint fields to be computed (field_name: unit)
    _output_fields: ClassVar[dict] = OUTPUT_FIELDS

    def compute_single_point_backward(self, flight_point: FlightPoint):
        """
        Compute input shaft power for a single flight point and updates input flight point.

        :param flight_point: flight_point: FlightPoint with thrust, airspeed and altitude
        """
        thrust = flight_point.thrust
        true_airspeed = max(flight_point.true_airspeed, LOWEST_SAFE_TAS)
        altitude = flight_point.altitude
        atmosphere = Atmosphere(altitude, altitude_in_feet=False)
        density = atmosphere.density

        propeller_diameter = scalarize(
            self.input_parameters["data:propulsion:propeller:diameter"].get_val()
        )
        max_power = scalarize(
            self.input_parameters["data:propulsion:propeller:rated_power"].get_val()
        )
        k_efficiency = scalarize(
            self.input_parameters["tuning:propulsion:propeller:k_efficiency"].get_val()
        )

        if flight_point.mach < LOW_SPEED_MACH_LIMIT:
            _LOGGER.debug(
                "Different model used for backward mode efficiency computation, expect "
                "discrepancies with forward mode."
            )

        efficiency = self._propeller_efficiency_adt(
            thrust, propeller_diameter, density, true_airspeed
        )
        efficiency *= K_CORR
        efficiency *= k_efficiency

        # Avoid division by zero
        if efficiency == 0:
            flight_point.propeller_shaft_power = float("inf")
            flight_point.propeller_power_rate = float("inf")
            flight_point.propeller_efficiency = efficiency
        else:
            flight_point.propeller_shaft_power = thrust * true_airspeed / efficiency
            flight_point.propeller_power_rate = flight_point.propeller_shaft_power / max_power
            flight_point.propeller_efficiency = efficiency

    def compute_single_point_forward(self, flight_point: FlightPoint):
        """
        Compute input thrust for a single flight point and updates input flight point.

        :param flight_point: flight_point: FlightPoint with shaft power, airspeed and altitude
        """
        # Handling each components constraints during the flight point computation might be
        # complicated, so they'll just be thrown out as constraints in the flight_points.csv file.
        # This means that models should behave properly when sightly out of their bounds
        max_power = scalarize(
            self.input_parameters["data:propulsion:propeller:rated_power"].get_val()
        )
        propeller_diameter = scalarize(
            self.input_parameters["data:propulsion:propeller:diameter"].get_val()
        )
        k_efficiency = scalarize(
            self.input_parameters["tuning:propulsion:propeller:k_efficiency"].get_val()
        )

        # Call the dedicated function with a round to ease cache hits
        mach = round(flight_point.mach, 4)
        altitude = round(flight_point.altitude, 0)
        propeller_shaft_power = round(flight_point.propeller_shaft_power, 0)

        flight_point.thrust, flight_point.propeller_efficiency = self._propeller_thrust(
            propeller_shaft_power, mach, altitude, propeller_diameter, k_efficiency
        )
        flight_point.propeller_power_rate = propeller_shaft_power / max_power

    @staticmethod
    @lru_cache(maxsize=125)
    def _propeller_thrust(
        propeller_shaft_power: float,
        mach: float,
        altitude: float,
        propeller_diameter: float,
        propeller_k_efficiency: float,
    ) -> (float, float):
        """
        Wrapper for the propeller thrust computation based on input flight conditions and shaft
        power. Serves as a way to cache results to potentially save time for an operation which
        can be "expensive" due to the call to fsolve. Static thrust formula is taken from
        :cite:`diehl1934static`

        :param propeller_shaft_power: propeller shaft power in W
        :param mach: Mach number
        :param altitude: altitude in m
        :param propeller_diameter: propeller diameter in m
        :param propeller_k_efficiency: propeller efficiency tuning factor
        """
        if propeller_shaft_power == 0.0:
            return 0.0, 0.0

        if mach < LOW_SPEED_MACH_LIMIT:
            # Formulation for low speed operation

            # Static thrust
            propeller_thrust_static = (
                55000.0
                * propeller_shaft_power
                / constants.hp
                / (1200.0 * propeller_diameter / constants.foot)
                * constants.pound_force
            )

            atmosphere = Atmosphere(altitude, altitude_in_feet=False)
            atmosphere.mach = mach

            propeller_thrust_initial_guess = (
                propeller_shaft_power
                * INITIAL_EFFICIENCY_GUESS
                / (max(LOWEST_SAFE_TAS, atmosphere.true_airspeed))
            )

            # thrust at mach=LOW_SPEED_MACH_LIMIT
            propeller_reference_thrust = fsolve(
                PropellerComponent._p_to_t,
                propeller_thrust_initial_guess,
                args=(
                    propeller_shaft_power,
                    LOW_SPEED_MACH_LIMIT,
                    altitude,
                    propeller_diameter,
                    propeller_k_efficiency,
                ),
            )[0]

            # Interpolate while mach is between [0,LOW_SPEED_MACH_LIMIT]
            propeller_thrust = np.interp(
                scalarize(mach),
                [0, LOW_SPEED_MACH_LIMIT],
                [scalarize(propeller_thrust_static), scalarize(propeller_reference_thrust)],
            )

        else:
            atmosphere = Atmosphere(altitude, altitude_in_feet=False)
            atmosphere.mach = mach

            # The minimal safe TAS is below the low speed Mach number, so no need for the max here
            propeller_thrust_initial_guess = (
                propeller_shaft_power * INITIAL_EFFICIENCY_GUESS / atmosphere.true_airspeed
            )

            propeller_thrust = fsolve(
                PropellerComponent._p_to_t,
                propeller_thrust_initial_guess,
                args=(
                    propeller_shaft_power,
                    mach,
                    altitude,
                    propeller_diameter,
                    propeller_k_efficiency,
                ),
            )[0]

        efficiency = propeller_thrust * atmosphere.true_airspeed / propeller_shaft_power

        return propeller_thrust, efficiency

    @staticmethod
    def _p_to_t(
        propeller_thrust: float,
        propeller_shaft_power: float,
        mach: float,
        altitude: float,
        propeller_diameter: float,
        propeller_k_efficiency: float,
    ) -> float:
        """
        It computes the difference between the propeller efficiency calculated using the input
        data and the theoretical efficiency calculated using the Actuator Disk Theory. The latter
        depends on the thrust, which is unknown at this point. Uses mach and altitude as input for
        consistency with parent function.

        :param propeller_thrust: propeller thrust in N
        :param propeller_shaft_power: propeller shaft power in W
        :param mach: Mach number
        :param altitude: altitude in m
        :param propeller_diameter: propeller diameter in meter
        :param propeller_k_efficiency: propeller efficiency tuning factor
        """

        atmosphere = Atmosphere(altitude, altitude_in_feet=False)
        atmosphere.mach = mach

        return (
            propeller_thrust * atmosphere.true_airspeed / propeller_shaft_power
        ) - PropellerComponent._propeller_efficiency_adt(
            propeller_thrust, propeller_diameter, atmosphere.density, atmosphere.true_airspeed
        ) * K_CORR * propeller_k_efficiency

    @staticmethod
    def _propeller_efficiency_adt(propeller_thrust, propeller_diameter, density, true_airspeed):
        """
        It computes the theoretical efficiency calculated using the Actuator Disk Theory. As it
        is a bottom level function used in multiple places it was kept as a function of density
        and TAS for simplicity.

        :param propeller_thrust: propeller thrust in N
        :param density: density in kg/m3
        :param true_airspeed: true airspeed in m/s
        :param propeller_diameter: propeller diameter in meter
        """
        return 2.0 / (
            1.0
            + (
                1.0
                + (
                    propeller_thrust
                    / (
                        0.5
                        * density
                        * constants.pi
                        / 4.0
                        * propeller_diameter**2
                        * true_airspeed**2
                    )
                )
            )
            ** 0.5
        )
