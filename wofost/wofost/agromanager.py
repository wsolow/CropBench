# Copyright (c) 2004-2024 Wageningen Environmental Research, Wageningen-UR
# Allard de Wit (allard.dewit@wur.nl), March 2024
"""Implementation of AgroManager and related classes for agromanagement actions in WOFOST.

Available classes:

  * CropCalendar: A class for handling cropping calendars
  * TimedEventDispatcher: A class for handling timed events (e.g. events connected to a date)
  * StateEventDispatcher: A class for handling state events (e.g. events that happen when a state variable reaches
    a certain values.
  * AgroManager: A class for handling all agromanagement events which encapsulates
    the CropCalendar and Timed/State events.
"""

import logging
from collections import Counter
from datetime import date, timedelta

from wofost import exceptions as exc
from wofost import signals
from wofost.base import (
    AncillaryObject,
    DispatcherObject,
    VariableKiosk,
)
from wofost.traitlets import Bool, Enum, Float, HasTraits, Instance, Int, List, Unicode


def cmp2(x, y):
    """
    Compare two values and return sign

    Surrogate for cmp() function in Python2
    """
    return (x > y) - (x < y)


def check_date_range(day, start, end):
    """returns True if start <= day < end

    Optionally, end may be None. in that case return True if start <= day

    :param day: the date that will be checked
    :param start: the start date of the range
    :param end: the end date of the range or None
    :return: True/False
    """

    if end is None:
        return start <= day
    else:
        return start <= day < end


def take_first(iterator):
    """Return the first item of the given iterator."""
    for item in iterator:
        return item


class CropCalendar(HasTraits, DispatcherObject):
    """A crop calendar for managing the crop cycle.

    A `CropCalendar` object is responsible for storing, checking, starting and ending
    the crop cycle. The crop calendar is initialized by providing the parameters needed
    for defining the crop cycle. At each time step the instance of `CropCalendar` is called
    and at dates defined by its parameters it initiates the appropriate actions:

    - sowing/emergence: A `crop_start` signal is dispatched including the parameters needed to
      start the new crop simulation object
    - maturity/harvest: the crop cycle is ended by dispatching a `crop_finish` signal with the
      appropriate parameters.

    :param kiosk: The WOFOST VariableKiosk instance
    :param crop_name: String identifying the crop
    :param variety_name: String identifying the variety
    :param crop_start_date: Start date of the crop simulation
    :param crop_start_type: Start type of the crop simulation ('sowing', 'emergence')
    :param crop_end_date: End date of the crop simulation
    :param crop_end_type: End type of the crop simulation ('harvest', 'maturity', 'earliest')
    :param max_duration: Integer describing the maximum duration of the crop cycle

    :return: A CropCalendar Instance
    """

    # Characteristics of the crop cycle
    crop_name = Unicode()
    variety_name = Unicode()
    crop_start_date = Instance(date)
    crop_start_type = Enum(["sowing", "emergence"])
    crop_end_date = Instance(date)
    crop_end_type = Enum(["maturity", "harvest", "earliest"])
    max_duration = Int()

    # system parameters
    kiosk = Instance(VariableKiosk)

    # Counter for duration of the crop cycle
    duration = Int(0)
    in_crop_cycle = Bool(False)

    def __init__(
        self,
        kiosk,
        *,
        crop_name=None,
        variety_name=None,
        crop_start_date=None,
        crop_start_type=None,
        crop_end_date=None,
        crop_end_type=None,
        max_duration=None,
    ):

        self.kiosk = kiosk
        self.crop_name = crop_name
        self.variety_name = variety_name
        self.crop_start_date = crop_start_date
        self.crop_start_type = crop_start_type
        self.crop_end_date = crop_end_date
        self.crop_end_type = crop_end_type
        self.max_duration = max_duration

        self._connect_signal(self._on_CROP_FINISH, signal=signals.crop_finish)

    def validate(self, campaign_start_date, next_campaign_start_date):
        """Validate the crop calendar internally and against the interval for
        the agricultural campaign.

        :param campaign_start_date: start date of this campaign
        :param next_campaign_start_date: start date of the next campaign
        """

        # Check that crop_start_date is before crop_end_date
        crop_end_date = self.crop_end_date
        if self.crop_end_type == "maturity":
            crop_end_date = self.crop_start_date + timedelta(days=self.max_duration)
        if self.crop_start_date >= crop_end_date:
            msg = "crop_end_date (%s) before or equal to crop_start_date (%s) for crop '%s'!"
            raise exc.WOFOSTError(msg % (self.crop_end_date, self.crop_start_date, self.crop_name))

        # check that crop_start_date is within the campaign interval
        r = check_date_range(self.crop_start_date, campaign_start_date, next_campaign_start_date)
        if not r:
            msg = (
                f"Start date ({self.crop_start_date}) for crop '{self.crop_name}' variety '{self.variety_name}' "
                f"not within campaign window ({campaign_start_date} - {next_campaign_start_date})."
            )
            raise exc.WOFOSTError(msg)

    def __call__(self, day):
        """Runs the crop calendar to determine if any actions are needed.

        :param day:  a date object for the current simulation day
        :param drv: the driving variables at this day
        :return: None
        """

        if self.in_crop_cycle:
            self.duration += 1

        # Start of the crop cycle
        if day == self.crop_start_date:  # Start a new crop
            self.duration = 0
            self.in_crop_cycle = True
            msg = f"Starting crop ({self.crop_name}) with variety ({self.variety_name}) on day {day}"
            self.logger.info(msg)
            self._send_signal(
                signal=signals.crop_start,
                day=day,
                crop_name=self.crop_name,
                variety_name=self.variety_name,
                crop_start_type=self.crop_start_type,
                crop_end_type=self.crop_end_type,
            )

        # end of the crop cycle
        finish_type = None
        if self.in_crop_cycle:
            # Check if crop_end_date is reached for CROP_END_TYPE harvest/earliest
            if self.crop_end_type in ["harvest", "earliest"] and day == self.crop_end_date:
                finish_type = "harvest"

            # Check for forced stop because maximum duration is reached
            if self.in_crop_cycle and self.duration == self.max_duration:
                finish_type = "max_duration"

        # If finish condition is reached send a signal to finish the crop
        if finish_type is not None:
            self.in_crop_cycle = False
            self._send_signal(signal=signals.crop_finish, day=day, finish_type=finish_type, crop_delete=True)

    def _on_CROP_FINISH(self):
        """Register that crop has reached the end of its cycle."""
        self.in_crop_cycle = False

    def get_end_date(self):
        """Return the end date of the crop cycle.

        This is either given as the harvest date or calculated as
        crop_start_date + max_duration

        :return: a date object
        """
        if self.crop_end_type in ["harvest", "earliest"]:
            return self.crop_end_date
        else:
            return self.crop_start_date + timedelta(days=self.max_duration)

    def get_start_date(self):
        """Returns the start date of the cycle. This is always self.crop_start_date

        :return: the start date
        """
        return self.crop_start_date

    @property
    def logger(self):
        loggername = f"{self.__class__.__module__}.{self.__class__.__name__}"
        return logging.getLogger(loggername)


class CropCalendarWithCropResidues(CropCalendar):
    """A crop calendar for managing the crop cycle including crop residues

    A `CropCalendarWithCropResidues` acts very similar as the normal `CropCalendar` but it includes
    the option to include crop residues into the soil profile when the crop cycle is finished.
    For this option it adds four extras parameters that define the biomass fractions of crop organs
    that are taken from the field and the depth at which the remains are ploughed into the soil.

    Note that specifying residue management only makes sense in WOFOST 8 in combination with the SNOMIN soil C/N model.
    For other model versions, the additional parameters will not have an impact.

    :param kiosk: The WOFOST VariableKiosk instance
    :param crop_name: String identifying the crop
    :param variety_name: String identifying the variety
    :param crop_start_date: Start date of the crop simulation
    :param crop_start_type: Start type of the crop simulation ('sowing', 'emergence')
    :param crop_end_date: End date of the crop simulation
    :param crop_end_type: End type of the crop simulation ('harvest', 'maturity', 'earliest')
    :param max_duration: Integer describing the maximum duration of the crop cycle
    :param frac_LV_harvested: Fraction [0.0-1.0] of total leaf biomass that is harvested
    :param frac_ST_harvested: Fraction [0.0-1.0] of total stem biomass that is harvested
    :param frac_SO_harvested: Fraction [0.0-1.0] of total storage organ biomass that is harvested
    :param ploughing_depth: Depth at which the organic matter is added to the soil.

    :return: A CropCalendarWithCropResidues Instance
    """

    frac_LV_harvested = Float()
    frac_ST_harvested = Float()
    frac_SO_harvested = Float()
    ploughing_depth = Float()

    def __init__(self, kiosk, *, frac_LV_harvested, frac_ST_harvested, frac_SO_harvested, ploughing_depth, **kwargs):
        super().__init__(kiosk, **kwargs)
        self.frac_LV_harvested = frac_LV_harvested
        self.frac_ST_harvested = frac_ST_harvested
        self.frac_SO_harvested = frac_SO_harvested
        self.ploughing_depth = ploughing_depth

    def _on_CROP_FINISH(self):
        """Register that crop has reached the end of its cycle and send signal for residue management."""
        self.in_crop_cycle = False
        self._send_signal(
            signal=signals.apply_crop_residues_snomin,
            frac_LV_harvested=self.frac_LV_harvested,
            frac_ST_harvested=self.frac_ST_harvested,
            frac_SO_harvested=self.frac_SO_harvested,
            ploughing_depth=self.ploughing_depth,
        )


class TimedEventsDispatcher(HasTraits, DispatcherObject):
    """Takes care handling events that are connected to a date.

    Events are handled by dispatching a signal (taken from the `signals` module)
    and providing the relevant parameters with the signal. TimedEvents can be
    most easily understood when looking at the definition in the agromanagement
    file. The following section (in YAML) provides the definition of two instances
    of TimedEventsDispatchers::

        TimedEvents:
        -   event_signal: irrigate
            name:  Timed irrigation events
            comment: All irrigation amounts in mm
            events_table:
            - 2000-01-01: {irrigation_amount: 20}
            - 2000-01-21: {irrigation_amount: 50}
            - 2000-03-18: {irrigation_amount: 30}
            - 2000-03-19: {irrigation_amount: 25}
        -   event_signal: apply_n
            name:  Timed N application table
            comment: All fertilizer amounts in kg/ha
            events_table:
            - 2000-01-10: {N_amount : 10, N_recovery: 0.7}
            - 2000-01-31: {N_amount : 30, N_recovery: 0.7}
            - 2000-03-25: {N_amount : 50, N_recovery: 0.7}
            - 2000-04-05: {N_amount : 70, N_recovery: 0.7}

    Each TimedEventDispatcher is defined by an `event_signal`, an optional name,
    an optional comment and the events_table. The events_table is list which provides
    for each date the parameters that should be dispatched with the given
    event_signal.
    """

    event_signal = None
    events_table = List()
    days_with_events = Instance(Counter)
    kiosk = Instance(VariableKiosk)
    logger = Instance(logging.Logger)
    name = Unicode()
    comment = Unicode()

    def __init__(self, kiosk, event_signal, name, comment, events_table):
        """Initialising a TimedEventDispatcher

        :param kiosk: an instance of the VariableKiosk
        :param event_signal: the signal to be dispatched when the event occurs (from wofost.signals)
        :param name: the name of the event dispatcher
        :param comment: A comment that will be used in log message
        :param events_table: The events table, the structure here is a list of dicts, with each dict having only
            one key/value with the key being the date of the event and the value a dict of parameter values
            that should be dispatched with the signal.
        """

        # set up logging
        loggername = f"{self.__class__.__module__}.{self.__class__.__name__}"
        self.logger = logging.getLogger(loggername)

        self.kiosk = kiosk
        self.events_table = events_table
        self.name = name
        self.comment = comment

        # get signal from signals module
        if not hasattr(signals, event_signal):
            msg = "Signal '%s'  not defined in wofost.signals module."
            raise exc.WOFOSTError(msg % event_signal)
        self.event_signal = getattr(signals, event_signal)

        # Build a counter for the days with events.
        self.days_with_events = Counter()
        for ev in self.events_table:
            self.days_with_events.update(ev.keys())

        # Check if there are days with two or more events under the
        # same signal which is not allowed.
        multi_days = []
        for day, count in self.days_with_events.items():
            if count > 1:
                multi_days.append(day)
        if multi_days:
            msg = "Found days with more than 1 event for events table '%s' on days: %s"
            raise exc.WOFOSTError(msg % (self.name, multi_days))

    def validate(self, campaign_start_date, next_campaign_start_date):
        """Validates the timed events given the campaign window

        :param campaign_start_date: Start date of the campaign
        :param next_campaign_start_date: Start date of the next campaign, can be None
        """
        for event in self.events_table:
            day = next(iter(event.keys()))
            r = check_date_range(day, campaign_start_date, next_campaign_start_date)
            if r is not True:
                msg = f"Timed event at day {day} not in campaign interval ({campaign_start_date} - {next_campaign_start_date})"
                raise exc.WOFOSTError(msg)

    def __call__(self, day):
        """Runs the TimedEventDispatcher to determine if any actions are needed.

        :param day: a date object for the current simulation day
        :return: None
        """
        if day not in self.days_with_events:
            return

        for event in self.events_table:
            if day in event:
                msg = f"Time event dispatched from '{self.name}' at day {day}"
                self.logger.info(msg)
                kwargs = event[day]
                self._send_signal(signal=self.event_signal, **kwargs)

    def get_end_date(self):
        """Returns the last date for which a timed event is given"""
        return max(self.days_with_events)


class StateEventsDispatcher(HasTraits, DispatcherObject):
    """Takes care handling events that are connected to a model state variable.

    Events are handled by dispatching a signal (taken from the `signals` module)
    and providing the relevant parameters with the signal. StateEvents can be
    most easily understood when looking at the definition in the agromanagement
    file. The following section (in YAML) provides the definition of two instances
    of StateEventsDispatchers::

        StateEvents:
        -   event_signal: apply_n
            event_state: DVS
            zero_condition: rising
            name: DVS-based N application table
            comment: all fertilizer amounts in kg/ha
            events_table:
            - 0.3: {N_amount : 1, N_recovery: 0.7}
            - 0.6: {N_amount: 11, N_recovery: 0.7}
            - 1.12: {N_amount: 21, N_recovery: 0.7}
        -   event_signal: irrigate
            event_state: SM
            zero_condition: falling
            name: Soil moisture driven irrigation scheduling
            comment: all irrigation amounts in cm of water
            events_table:
            - 0.15: {irrigation_amount: 20}


    Each StateEventDispatcher is defined by an `event_signal`, an `event_state` (e.g. the model
    state that triggers the event) and a `zero condition`. Moreover, an optional name and an
    optional comment can be provided. Finally the events_table specifies at which model state values
    the event occurs. The events_table is a list which provides for each state the parameters that
    should be dispatched with the given event_signal.

    For finding the time step at which a state event occurs WOFOST uses the concept of `zero-crossing`.
    This means that a state event is triggered when (`model_state` - `event_state`) equals or
    crosses zero. The `zero_condition` defines how this crossing should take place. The value of `zero_condition`
    can be:

    * `rising`: the event is triggered when (`model_state` - `event_state`) goes from a negative value towards
       zero or a positive value.
    * `falling`: the event is triggered when (`model_state` - `event_state`) goes from a positive value towards
       zero or a negative value.
    * `either`: the event is triggered when (`model_state` - `event_state`) crosses or reaches zero from any
       direction.

    The impact of the zero_condition can be illustrated using the example definitions above.
    The development stage of the crop (DVS) only increases from 0 at emergence to 2 at maturity. A StateEvent
    set on the DVS (first example) will therefore logically have a zero_condition 'rising' although 'either'
    could be used as well. A DVS-based event will not occur with zero_condition set to 'falling' as the value
    of DVS will not decrease.

    The soil moisture (SM) however can both increase and decrease. A StateEvent for applying irrigation (second
    example) will therefore be specified with a zero_condition 'falling' because the event must be triggered
    when the soil moisture level reaches or crosses the minimum level specified by the events_table. Note that
    if we set the zero_condition to 'either' the event would probably occur again the next time-step because
    the irrigation amount increase the soil moisture and (`model_state` - `event_state`) crosses zero again
    but from the other direction.
    """

    event_signal = None
    event_state = Unicode()
    zero_condition = Enum(["rising", "falling", "either"])
    events_table = List()
    kiosk = Instance(VariableKiosk)
    logger = Instance(logging.Logger)
    name = Unicode()
    comment = Unicode()
    previous_signs = List()

    def __init__(self, kiosk, event_signal, event_state, zero_condition, name, comment, events_table):
        """Initialising a StateEventDispatcher

        :param kiosk: an instance of the VariableKiosk
        :param event_signal: the signal to be dispatched when the event occurs (from wofost.signals)
        :param event_state: the name of the state variable that should trigger the event
        :param zero_condition: the zero_condition, one of 'rising'|'falling'|'either'
        :param name: the name of the event dispatcher
        :param comment: A comment that will be used in log message
        :param events_table: The events table, the structure here is a list of dicts, with each dict having only
               one key/value with the key being the value of the state that should trigger the event and the
               value a dict of parameter values that should be dispatched with the signal.
        """

        # set up logging
        loggername = f"{self.__class__.__module__}.{self.__class__.__name__}"
        self.logger = logging.getLogger(loggername)

        self.kiosk = kiosk
        self.events_table = events_table
        self.zero_condition = zero_condition
        self.event_state = event_state
        self.name = name
        self.comment = comment

        # assign evaluation function for states
        if self.zero_condition == "falling":
            self._evaluate_state = self._zero_condition_falling
        elif self.zero_condition == "rising":
            self._evaluate_state = self._zero_condition_rising
        elif self.zero_condition == "either":
            self._evaluate_state = self._zero_condition_either

        # assign Nones to self.zero_condition_signs to signal
        # that the sign have not yet been evaluated
        self.previous_signs = [None] * len(self.events_table)

        # get signal from signals module
        if not hasattr(signals, event_signal):
            msg = "Signal '%s' not defined in wofost.signals module."
            raise exc.WOFOSTError(msg % event_signal)
        self.event_signal = getattr(signals, event_signal)

        # Build a counter for the state events.
        self.states_with_events = Counter()
        for ev in self.events_table:
            self.states_with_events.update(ev.keys())

        # Check if there are days with two or more events under the
        # same signal which is not allowed.
        multi_states = []
        for state, count in self.states_with_events.items():
            if count > 1:
                multi_states.append(state)
        if multi_states:
            msg = "Found states with more than 1 event for events table '%s' for state: %s"
            raise exc.WOFOSTError(msg % (self.name, multi_states))

    def __call__(self, day):
        """Runs the TimedEventDispatcher to determine if any actions are needed.

        :param day: a date object for the current simulation day
        :return: None
        """
        if self.event_state not in self.kiosk:
            msg = f"State variable '{self.event_state}' not (yet) available in kiosk!"
            self.logger.warning(msg)
            return

        # Determine if any event should be trigger based on the current state and
        # the event_condition.
        self.day = day
        current_state = self.kiosk[self.event_state]
        zero_condition_signs = []
        for event, zero_condition_sign in zip(self.events_table, self.previous_signs):
            state, keywords = take_first(event.items())
            zcs = self._evaluate_state(current_state, state, keywords, zero_condition_sign)
            zero_condition_signs.append(zcs)
        self.previous_signs = zero_condition_signs

    def _zero_condition_falling(self, current_state, state, keywords, zero_condition_sign):
        sign = cmp2(current_state - state, 0)

        # is None: e.g. called the first time and zero_condition_sign is not yet calculated
        if zero_condition_sign is None:
            return sign

        if zero_condition_sign == 1 and sign in [-1, 0]:
            msg = f"State event dispatched on {self.day} from '{self.name}' at event_state {state}: {keywords}"
            self.logger.info(msg)
            self._send_signal(signal=self.event_signal, **keywords)

        return sign

    def _zero_condition_rising(self, current_state, state, keywords, zero_condition_sign):
        sign = cmp2(current_state - state, 0)

        # is None: e.g. called the first time and zero_condition_sign is not yet calculated
        if zero_condition_sign is None:
            return sign

        if zero_condition_sign == -1 and sign in [0, 1]:
            msg = f"State event dispatched on {self.day} from '{self.name}' at event_state {state}: {keywords}"
            self.logger.info(msg)
            self._send_signal(signal=self.event_signal, **keywords)

        return sign

    def _zero_condition_either(self, current_state, state, keywords, zero_condition_sign):
        sign = cmp2(current_state - state, 0)

        # is None: e.g. called the first time and zero_condition_sign is not yet calculated
        if zero_condition_sign is None:
            return sign

        if (zero_condition_sign == 1 and sign in [-1, 0]) or (zero_condition_sign == -1 and sign in [0, 1]):
            msg = f"State event dispatched on {self.day} from '{self.name}' at event_state {state}: {keywords}"
            self.logger.info(msg)
            self._send_signal(signal=self.event_signal, **keywords)

        return sign


class ScalarAgroManager(AncillaryObject):
    """Class for continuous AgroManagement actions including crop rotations and events.

    See also the documentation for the classes `CropCalendar`, `CropCalendarWithCropResidues`,
    `TimedEventDispatcher` and `StateEventDispatcher`.

    The AgroManager takes care of executing agromanagent actions that typically occur on agricultural
    fields including planting and harvesting of the crop, as well as management actions such as fertilizer
    application, irrigation, mowing and spraying.

    The agromanagement during the simulation is implemented as a sequence of campaigns. Campaigns start on a
    prescribed calendar date and finalize when the next campaign starts. The simulation ends either explicitly by
    provided a trailing empty campaign or by deriving the end date from the crop calendar and timed events in the
    last campaign. See also the section below on `end_date` property.
    Each campaign is characterized by zero or one crop calendar, zero or more timed events and zero or more
    state events.

    The structure of the data needed as input for AgroManager is most easily understood with the example
    (in YAML) below. The definition consists of three campaigns, the first starting on 1999-08-01, the second
    starting on 2000-09-01 and the last campaign starting on 2001-03-01. The first campaign consists of a crop
    calendar for winter-wheat starting with sowing at the given crop_start_date. During the campaign there are
    timed events for irrigation at 2000-05-25 and 2000-06-30. Moreover, there are state events for  fertilizer
    application (event_signal: apply_n) given by development stage (DVS) at DVS 0.3, 0.6 and 1.12. Residues from
    the crop are added to the soil at harvest based on the harvested fractions and the ploughing depth. Note that
    the residue management only makes sense in WOFOST 8 in combination with the SNOMIN soil C/N model.

    The second campaign has no crop calendar, timed events or state events. This means that this is a period of
    bare soil with only the water balance running. The third campaign is for fodder maize sown at 2001-04-15
    with two series of timed events (one for irrigation and one for N application) and no state events.
    The end date of the simulation in this case will be 2001-11-01 (2001-04-15 + 200 days).

    An example of an agromanagement definition file::

        AgroManagement:
        - 1999-08-01:
            CropCalendarWithCropResidues:
                crop_name: wheat
                variety_name: winter-wheat
                crop_start_date: 1999-09-15
                crop_start_type: sowing
                crop_end_date:
                crop_end_type: maturity
                max_duration: 300
                frac_LV_harvested: 0.5
                frac_ST_harvested: 0.7
                frac_SO_harvested: 1.0
                ploughing_depth: 15
            TimedEvents:
            -   event_signal: irrigate
                name:  Timed irrigation events
                comment: All irrigation amounts in cm
                events_table:
                - 2000-05-25: {irrigation_amount: 3.0}
                - 2000-06-30: {irrigation_amount: 2.5}
            StateEvents:
            -   event_signal: apply_n
                event_state: DVS
                zero_condition: rising
                name: DVS-based N application table
                comment: all fertilizer amounts in kg/ha
                events_table:
                - 0.3: {N_amount : 1, N_recovery: 0.7}
                - 0.6: {N_amount: 11, N_recovery: 0.7}
                - 1.12: {N_amount: 21, N_recovery: 0.7}
        - 2000-09-01:
            CropCalendar:
            TimedEvents:
            StateEvents
        - 2001-03-01:
            CropCalendar:
                crop_name: maize
                variety_name: fodder-maize
                crop_start_date: 2001-04-15
                crop_start_type: sowing
                crop_end_date:
                crop_end_type: maturity
                max_duration: 200
            TimedEvents:
            -   event_signal: irrigate
                name:  Timed irrigation events
                comment: All irrigation amounts in cm
                events_table:
                - 2001-06-01: {irrigation_amount: 2.0}
                - 2001-07-21: {irrigation_amount: 5.0}
                - 2001-08-18: {irrigation_amount: 3.0}
                - 2001-09-19: {irrigation_amount: 2.5}
            -   event_signal: apply_n
                name:  Timed N application table
                comment: All fertilizer amounts in kg/ha
                events_table:
                - 2001-05-25: {N_amount : 50, N_recovery: 0.7}
                - 2001-07-05: {N_amount : 70, N_recovery: 0.7}
            StateEvents:

    """

    # campaign start dates
    campaign_start_dates = List()

    # Overall engine start date and end date
    _start_date = Instance(date)
    _end_date = Instance(date)

    # campaign definitions
    crop_calendars = List()
    timed_event_dispatchers = List()
    state_event_dispatchers = List()

    _tmp_date = None  # Helper variable
    _icampaign = 0  # count the campaigns

    def initialize(self, kiosk, agromanagement):
        """Initialize the AgroManager.

        :param kiosk: A WOFOST variable Kiosk
        :param agromanagement: the agromanagement definition, see the example above in YAML.
        """

        self.kiosk = kiosk
        self.crop_calendars = []
        self.timed_event_dispatchers = []
        self.state_event_dispatchers = []
        self.campaign_start_dates = []

        # Connect CROP_FINISH signal with handler
        self._connect_signal(self._on_CROP_FINISH, signals.crop_finish)

        # If there is an "AgroManagement" item defined then we first need to get
        # the contents defined within that item
        if "AgroManagement" in agromanagement:
            agromanagement = agromanagement["AgroManagement"]

        # First get and validate the dates of the different campaigns
        for campaign in agromanagement:
            # Check if campaign start dates is in chronological order
            campaign_start_date = take_first(campaign.keys())
            self._check_campaign_date(campaign_start_date)
            self.campaign_start_dates.append(campaign_start_date)

        # Add None to the list of campaign dates to signal the end of the
        # number of campaigns.
        self.campaign_start_dates.append(None)

        # Walk through the different campaigns and build crop calendars and
        # timed/state event dispatchers
        for campaign, this_campaign_start, next_campaign_start in zip(
            agromanagement, self.campaign_start_dates[:-1], self.campaign_start_dates[1:]
        ):
            # Get the campaign definition for the start date
            campaign_def = campaign[this_campaign_start]

            if self._is_empty_campaign(campaign_def):  # no campaign definition for this campaign, e.g. fallow
                self.crop_calendars.append(None)
                self.timed_event_dispatchers.append(None)
                self.state_event_dispatchers.append(None)
                continue

            # Available crop calendar types
            crop_calendar_types = {
                "CropCalendar": CropCalendar,
                "CropCalendarWithCropResidues": CropCalendarWithCropResidues,
            }
            # check and process crop calendar types
            for calendar_type, calendar_class in crop_calendar_types.items():
                if calendar_type in campaign_def:
                    cc_def = campaign_def[calendar_type]
                else:
                    continue
                if cc_def is not None:
                    cc = calendar_class(kiosk, **cc_def)
                    cc.validate(this_campaign_start, next_campaign_start)
                    self.crop_calendars.append(cc)
                else:
                    self.crop_calendars.append(None)
                break
            else:
                msg = f"No crop calendar found. Available crop calendar types: {list(crop_calendar_types.keys())}"
                self.logger.error(msg)
                raise exc.WOFOSTError(msg)

            # Get definition of timed events and build TimedEventsDispatchers
            te_def = campaign_def["TimedEvents"]
            if te_def is not None:
                te_dsp = self._build_TimedEventDispatchers(kiosk, te_def)
                for te in te_dsp:
                    te.validate(this_campaign_start, next_campaign_start)
                self.timed_event_dispatchers.append(te_dsp)
            else:
                self.timed_event_dispatchers.append(None)

            # Get definition of state events and build StateEventsDispatchers
            se_def = campaign_def["StateEvents"]
            if se_def is not None:
                se_dsp = self._build_StateEventDispatchers(kiosk, se_def)
                self.state_event_dispatchers.append(se_dsp)
            else:
                self.state_event_dispatchers.append(None)

    def _is_empty_campaign(self, campaign_def):
        """ "Check if the campaign definition is empty"""

        if campaign_def is None:
            return True

        r = []
        for attr in ["CropCalendar", "CropCalendarWithCropResidues", "TimedEvents", "StateEvents"]:
            if attr in campaign_def:
                if campaign_def[attr] is None:
                    r.append(True)
                else:
                    r.append(False)
        return bool(all(r))

    @property
    def start_date(self):
        """Retrieves the start date of the agromanagement sequence, e.g. the first simulation date

        :return: a date object
        """
        if self._start_date is None:
            self._start_date = take_first(self.campaign_start_dates)

        return self._start_date

    @property
    def end_date(self):
        """Retrieves the end date of the agromanagement sequence, e.g. the last simulation date.

        :return: a date object

        Getting the last simulation date is more complicated because there are two options.

        **1. Adding an explicit trailing empty campaign**

        The first option is to explicitly define the end date of the simulation by adding a
        'trailing empty campaign' to the agromanagement definition.
        An example of an agromanagement definition with a 'trailing empty campaigns' (YAML format) is
        given below. This example will run the simulation until 2001-01-01::

            Version: 1.0
            AgroManagement:
            - 1999-08-01:
                CropCalendar:
                    crop_name: winter-wheat
                    variety_name: winter-wheat
                    crop_start_date: 1999-09-15
                    crop_start_type: sowing
                    crop_end_date:
                    crop_end_type: maturity
                    max_duration: 300
                TimedEvents:
                StateEvents:
            - 2001-01-01:

        Note that in configurations where the last campaign contains a definition for state events, a trailing
        empty campaign *must* be provided because the end date cannot be determined. The following campaign
        definition will therefore lead to an error::

            Version: 1.0
            AgroManagement:
            - 2001-01-01:
                CropCalendar:
                    crop_name: maize
                    variety_name: fodder-maize
                    crop_start_date: 2001-04-15
                    crop_start_type: sowing
                    crop_end_date:
                    crop_end_type: maturity
                    max_duration: 200
                TimedEvents:
                StateEvents:
                -   event_signal: apply_n
                    event_state: DVS
                    zero_condition: rising
                    name: DVS-based N application table
                    comment: all fertilizer amounts in kg/ha
                    events_table:
                    - 0.3: {N_amount : 1, N_recovery: 0.7}
                    - 0.6: {N_amount: 11, N_recovery: 0.7}
                    - 1.12: {N_amount: 21, N_recovery: 0.7}


        **2. Without an explicit trailing campaign**

        The second option is that there is no trailing empty campaign and in that case the end date of the simulation
        is retrieved from the crop calendar and/or the timed events that are scheduled. In the example below, the
        end date will be 2000-08-05 as this is the harvest date and there are no timed events scheduled after this
        date::

            Version: 1.0
            AgroManagement:
            - 1999-09-01:
                CropCalendar:
                    crop_name: wheat
                    variety_name: winter-wheat
                    crop_start_date: 1999-10-01
                    crop_start_type: sowing
                    crop_end_date: 2000-08-05
                    crop_end_type: harvest
                    max_duration: 330
                TimedEvents:
                -   event_signal: irrigate
                    name:  Timed irrigation events
                    comment: All irrigation amounts in cm
                    events_table:
                    - 2000-05-01: {irrigation_amount: 2, efficiency: 0.7}
                    - 2000-06-21: {irrigation_amount: 5, efficiency: 0.7}
                    - 2000-07-18: {irrigation_amount: 3, efficiency: 0.7}
                StateEvents:

        In the case that there is no harvest date provided and the crop runs till maturity, the end date from
        the crop calendar will be estimated as the crop_start_date plus the max_duration.

        """
        if self._end_date is None:
            # First check if the last campaign definition is an empty trailing campaign and use that date.
            if (
                self.crop_calendars[-1] is None
                and self.timed_event_dispatchers[-1] is None
                and self.state_event_dispatchers[-1] is None
            ):
                self._end_date = self.campaign_start_dates[-2]  # use -2 here because None is
                # appended to campaign_start_dates
                return self._end_date

            # Check if there are state events defined in the last campaign without specifying the end date
            # explicitly with an trailing empty campaign
            if self.state_event_dispatchers[-1] is not None:
                msg = (
                    "In the AgroManagement definition, the last campaign contains StateEvents. "
                    "When specifying StateEvents, the end date of the campaign must be explicitly"
                    "given by a trailing empty campaign."
                )
                raise exc.WOFOSTError(msg)

            # Walk over the crop calendars and timed events to get the last date.
            cc_dates = []
            te_dates = []
            for cc, teds in zip(self.crop_calendars, self.timed_event_dispatchers):
                if cc is not None:
                    cc_dates.append(cc.get_end_date())
                if teds is not None:
                    te_dates.extend([t.get_end_date() for t in teds])

            # If no end dates can be found raise an error because the agromanagement sequence
            # consists only of empty campaigns
            if not cc_dates and not te_dates:
                msg = "Empty agromanagement definition: no campaigns with crop calendars or timed events provided!"
                raise exc.WOFOSTError(msg)

            end_date = date(1, 1, 1)
            if cc_dates:
                end_date = max(max(cc_dates), end_date)
            if te_dates:
                end_date = max(max(te_dates), end_date)
            self._end_date = end_date

        return self._end_date

    def _check_campaign_date(self, campaign_start_date):
        """
        :param campaign_start_date: Start date of the agricultural campaign
        :return: None
        """
        if not isinstance(campaign_start_date, date):
            msg = "Campaign start must be given as a date."
            raise exc.WOFOSTError(msg)

        if self._tmp_date is None:
            self._tmp_date = campaign_start_date
        else:
            if campaign_start_date <= self._tmp_date:
                msg = "The agricultural campaigns are not sequential in the agromanagement definition."
                raise exc.WOFOSTError(msg)

    def _build_TimedEventDispatchers(self, kiosk, event_definitions):
        r = []
        for ev_def in event_definitions:
            ev_dispatcher = TimedEventsDispatcher(kiosk, **ev_def)
            r.append(ev_dispatcher)
        return r

    def _build_StateEventDispatchers(self, kiosk, event_definitions):
        r = []
        for ev_def in event_definitions:
            ev_dispatcher = StateEventsDispatcher(kiosk, **ev_def)
            r.append(ev_dispatcher)
        return r

    def __call__(self, day, drv):
        """Calls the AgroManager to execute and crop calendar actions, timed or state events.

        :param day: The current simulation date
        :param drv: The driving variables for the current day
        :return: None
        """

        # Check if the agromanager should switch to a new campaign
        if day == self.campaign_start_dates[self._icampaign + 1]:
            self._icampaign += 1
            # if new campaign, throw out the previous campaign definition
            self.crop_calendars.pop(0)
            self.timed_event_dispatchers.pop(0)
            self.state_event_dispatchers.pop(0)

        # call handlers for the crop calendar, timed and state events
        if self.crop_calendars[0] is not None:
            self.crop_calendars[0](day)

        if self.timed_event_dispatchers[0] is not None:
            for ev_dsp in self.timed_event_dispatchers[0]:
                ev_dsp(day)

        if self.state_event_dispatchers[0] is not None:
            for ev_dsp in self.state_event_dispatchers[0]:
                ev_dsp(day)

    def _on_CROP_FINISH(self, day):
        """Send signal to terminate after the crop cycle finishes.

        The simulation will be terminated when the following conditions are met:
        1. There are no campaigns defined after the current campaign
        2. There are no StateEvents active
        3. There are no TimedEvents scheduled after the current date.
        """

        if self.campaign_start_dates[self._icampaign + 1] is not None:
            return  # e.g. There is a next campaign defined

        if self.state_event_dispatchers[0] is not None:
            return  # there are state events active that may trigger in the future

        if self.timed_event_dispatchers[0] is not None:
            end_dates = [t.get_end_date() for t in self.timed_event_dispatchers[0]]
            if end_dates and max(end_dates) > day:  # There is at least one scheduled event after the current day
                return
        self._send_signal(signal=signals.terminate)

    @property
    def ndays_in_crop_cycle(self):
        """Returns the number of days of the current cropping cycle.

        Returns zero if no crop cycle is active.
        """

        if self.crop_calendars[0] is None:
            return 0
        else:
            return self.crop_calendars[0].duration

    def __str__(self):
        return (
            f"{ScalarAgroManager.__name__} applying {len(self.campaign_start_dates)} "
            f"starting {self._start_date}, ending {self._end_date}"
        )


# =============================================================================================
# Batched AgroManager (CropBench 2026)
# =============================================================================================
import numpy as np
import torch


class _TimedGroup:
    def __init__(self, pos, signal, keys):
        self.pos, self.signal, self.keys = pos, signal, keys
        self.days = {}  # ordinal -> list of (env, kwargs)


class _StateGroup:
    def __init__(self, pos, signal, event_state, zero_condition, keys):
        self.pos, self.signal, self.event_state = pos, signal, event_state
        self.zero_condition, self.keys = zero_condition, keys
        self.entries = {}  # env -> (list of (threshold, kwargs), window_start_ord, window_end_ord)


class AgroManager(AncillaryObject):
    """Batched AgroManager: one agromanagement definition per environment.

    Every definition is parsed and validated by the scalar ``ScalarAgroManager`` (same rules as
    scalar WOFOST). At run time the crop calendar, timed events and state events of all
    environments are evaluated together and signals are sent with a ``mask`` of the
    environments concerned and tensor payloads.

    Restrictions of the batched version: all environments share the simulation start date
    (shared calendar) and every environment has exactly one crop calendar (no rotations).
    """

    start_date = Instance(date)
    _icampaign = 0

    def __setattr__(self, attr, value):
        # batched state (tensors, tables) is stored as plain attributes
        if self.has_trait(attr) or attr.startswith("_trait"):
            HasTraits.__setattr__(self, attr, value)
        else:
            object.__setattr__(self, attr, value)

    def initialize(self, kiosk, agromanagement_list):
        self.kiosk = kiosk
        ctx = kiosk.ctx
        self.ctx = ctx
        n = ctx.n
        if len(agromanagement_list) != n:
            raise exc.WOFOSTError("Need one agromanagement definition per environment")
        self._agro_defs = list(agromanagement_list)
        self.static_control = False  # CUDA graph mode: CROP_START sent every step (masked)
        # crop start / harvest by actions instead of the calendar dates (set by the Engine)
        self.manual_crop_start = False
        self.manual_crop_finish = False
        need = self._build(self._agro_defs)
        ctx.max_amendments, ctx.max_crop_days, ctx.residues_possible = need
        self._need = need
        dev = ctx.device
        self.duration = torch.zeros(n, dtype=torch.int64, device=dev)
        self.in_crop_cycle = torch.zeros(n, dtype=torch.bool, device=dev)
        self._connect_signal(self._on_CROP_FINISH, signals.crop_finish)
        self._connect_signal(self._on_CROP_START, signals.crop_start)

    def reset_envs(self, mask_host, new_defs):
        """Replace the agromanagement of the envs in ``mask_host`` (list of bool) by ``new_defs``
        (dict env -> definition) and restart their schedules. Other envs keep their schedule state."""
        ctx = self.ctx
        old_specs = list(self._crop_specs)
        old_state = self._state
        defs = list(self._agro_defs)
        for i, d in new_defs.items():
            defs[i] = d
        need = self._build(defs)
        if need[0] > self._need[0] or need[1] > self._need[1] or (need[2] and not self._need[2]):
            raise exc.WOFOSTError(
                f"The new agromanagement needs more capacity (amendments {need[0]} > {self._need[0]}, crop "
                f"days {need[1]} > {self._need[1]}, residues {need[2]}/{self._need[2]}) than the engine was built with."
            )
        for i in new_defs:
            if self._crop_specs[i] != old_specs[i]:
                raise NotImplementedError(
                    f"Changing the crop/variety of an environment on reset is not supported (env {i}: {old_specs[i]!s} -> {self._crop_specs[i]!s})"
                )
        self._residues_possible = self._need[2]
        self._agro_defs = defs
        m = torch.tensor(mask_host, dtype=torch.bool, device=ctx.device)
        self.duration = torch.where(m, torch.zeros_like(self.duration), self.duration)
        self.in_crop_cycle = self.in_crop_cycle & ~m
        for key, g in self._state.items():
            og = old_state.get(key)
            if og is not None:
                E = min(g.prev.shape[1], og.prev.shape[1])
                prev = g.prev.clone()
                prev[:, :E] = og.prev[:, :E]
                g.prev = torch.where(m.unsqueeze(1), g.prev, prev)
                g.group = og.group

    def _build(self, agromanagement_list):
        """(Re)build all per-environment schedule tables from the definitions (host work).
        Returns the capacities needed (max_amendments, max_crop_days, residues_possible)."""
        ctx = self.ctx
        n = ctx.n
        self._scalar = []
        starts, ends = [], []
        for agro in agromanagement_list:
            sam = ScalarAgroManager(VariableKiosk(), agro)
            self._scalar.append(sam)
            starts.append(sam.start_date)
            ends.append(sam.end_date)
        self.start_dates = starts  # per-environment clocks
        self.start_date = min(starts)
        self.end_dates = ends
        dev = ctx.device

        # ---- crop calendars (exactly one per env, no rotations)
        self._crop_specs = []
        cc_start, cc_end, cc_endtype, cc_maxdur, cc_ws, cc_we, has = [], [], [], [], [], [], []
        self._campaign_ords = []
        for sam in self._scalar:
            camp = [d.toordinal() for d in sam.campaign_start_dates[:-1]]
            self._campaign_ords.append(camp)
            ccs = [(i, cc) for i, cc in enumerate(sam.crop_calendars) if cc is not None]
            if len(ccs) > 1:
                raise exc.WOFOSTError(
                    "Crop rotations (more than one crop calendar) are not supported in batched WOFOST."
                )
            if not ccs:
                self._crop_specs.append(None)
                has.append(False)
                cc_start.append(-1)
                cc_end.append(-1)
                cc_endtype.append(0)
                cc_maxdur.append(-1)
                cc_ws.append(-1)
                cc_we.append(-1)
                continue
            ic, cc = ccs[0]
            self._crop_specs.append((cc.crop_name, cc.variety_name, cc.crop_start_type, cc.crop_end_type))
            has.append(True)
            cc_start.append(cc.crop_start_date.toordinal())
            cc_end.append(cc.crop_end_date.toordinal() if cc.crop_end_date is not None else -1)
            cc_endtype.append(signals.CROP_END_TYPES.index(cc.crop_end_type))
            cc_maxdur.append(int(cc.max_duration))
            cc_ws.append(camp[ic])
            nxt = sam.campaign_start_dates[ic + 1]
            cc_we.append(nxt.toordinal() if nxt is not None else 10**9)
        # crop residues (CropCalendarWithCropResidues -> SNOMIN amendments at crop finish)
        res = {"frac_LV_harvested": [], "frac_ST_harvested": [], "frac_SO_harvested": [], "ploughing_depth": []}
        has_res = []
        for sam in self._scalar:
            ccs = [cc for cc in sam.crop_calendars if cc is not None]
            r_cc = ccs[0] if ccs and isinstance(ccs[0], CropCalendarWithCropResidues) else None
            has_res.append(r_cc is not None)
            for k in res:
                res[k].append(float(getattr(r_cc, k)) if r_cc is not None else 0.0)
        self._has_residues = torch.tensor(has_res, dtype=torch.bool, device=dev)
        self._residues = {k: torch.tensor(v, dtype=ctx.dtype, device=dev) for k, v in res.items()}
        L = lambda v: torch.tensor(v, dtype=torch.int64, device=dev)
        self.has_crop = torch.tensor(has, dtype=torch.bool, device=dev)
        self._cc_start, self._cc_end, self._cc_endtype = L(cc_start), L(cc_end), L(cc_endtype)
        self._cc_maxdur, self._cc_ws, self._cc_we = L(cc_maxdur), L(cc_ws), L(cc_we)

        # ---- timed and state events
        self._timed = {}
        self._state = {}
        for i, sam in enumerate(self._scalar):
            for ic, (teds, seds) in enumerate(zip(sam.timed_event_dispatchers, sam.state_event_dispatchers)):
                ws = self._campaign_ords[i][ic]
                nxt = sam.campaign_start_dates[ic + 1]
                we = nxt.toordinal() if nxt is not None else 10**9
                for p, ted in enumerate(teds or []):
                    for ev in ted.events_table:
                        d, kw = take_first(ev.items())
                        key = (p, ted.event_signal, tuple(sorted(kw)))
                        g = self._timed.setdefault(key, _TimedGroup(p, ted.event_signal, tuple(sorted(kw))))
                        g.days.setdefault(d.toordinal(), []).append((i, kw))
                for p, sed in enumerate(seds or []):
                    tbl = [take_first(ev.items()) for ev in sed.events_table]
                    keys = tuple(sorted(set().union(*[set(kw) for _, kw in tbl]))) if tbl else ()
                    key = (p, sed.event_signal, sed.event_state, sed.zero_condition, keys)
                    g = self._state.setdefault(
                        key, _StateGroup(p, sed.event_signal, sed.event_state, sed.zero_condition, keys)
                    )
                    if i in g.entries:
                        raise exc.WOFOSTError("Duplicate state event group for one environment")
                    g.entries[i] = (tbl, ws, we)
        self._timed_groups = sorted(self._timed.values(), key=lambda g: g.pos)
        for g in self._timed_groups:
            per_env = [[] for _ in range(n)]
            for o_, evs in sorted(g.days.items()):
                for i, kw in evs:
                    per_env[i].append((o_, kw))
            E = max(1, max(len(x) for x in per_env))
            ords = torch.full((n, E), -1, dtype=torch.int64)
            payload = {k: torch.zeros((n, E), dtype=ctx.dtype) for k in g.keys}
            for i, evs in enumerate(per_env):
                for e, (o_, kw) in enumerate(evs):
                    ords[i, e] = o_
                    for k, v in kw.items():
                        payload[k][i, e] = float(v)
            g.ords = ords.to(dev)
            g.payload = {k: v.to(dev) for k, v in payload.items()}
        self._state_groups = sorted(self._state.values(), key=lambda g: g.pos)
        for g in self._state_groups:
            E = max(len(tbl) for tbl, _, _ in g.entries.values())
            thr = torch.zeros((n, E), dtype=ctx.dtype, device=dev)
            valid = torch.zeros((n, E), dtype=torch.bool, device=dev)
            ws = torch.full((n,), 10**9, dtype=torch.int64, device=dev)
            we = torch.full((n,), -1, dtype=torch.int64, device=dev)
            payload = {k: torch.zeros((n, E), dtype=ctx.dtype, device=dev) for k in g.keys}
            for i, (tbl, a, b) in g.entries.items():
                ws[i], we[i] = a, b
                for e, (t, kw) in enumerate(tbl):
                    thr[i, e] = float(t)
                    valid[i, e] = True
                    for k, v in kw.items():
                        payload[k][i, e] = float(v)
            g.thr, g.valid, g.ws, g.we, g.payload = thr, valid, ws, we, payload
            g.prev = torch.full((n, E), 2, dtype=torch.int64, device=dev)  # 2 = None
            g.group = None

        # capacity needed for SNOMIN amendment pools (1 base row + one per amendment)
        n_am = [0] * n
        for g in self._timed_groups:
            if g.signal == signals.apply_n_snomin:
                for evs in g.days.values():
                    for i, _ in evs:
                        n_am[i] += 1
        for g in self._state_groups:
            if g.signal == signals.apply_n_snomin:
                for i, (tbl, _, _) in g.entries.items():
                    n_am[i] += len(tbl)
        for i, sam in enumerate(self._scalar):
            if any(isinstance(cc, CropCalendarWithCropResidues) for cc in sam.crop_calendars):
                n_am[i] += 2
        max_amendments = 1 + max(n_am + [0])
        max_crop_days = max([m for m in cc_maxdur if m > 0] + [1]) + 1

        # rule "terminate after the crop finishes" (scalar AgroManager._on_CROP_FINISH), per env,
        # evaluated in the campaign of the crop calendar
        may, last = [], []
        for i, sam in enumerate(self._scalar):
            ics = [j for j, cc in enumerate(sam.crop_calendars) if cc is not None]
            if not ics:
                may.append(False)
                last.append(0)
                continue
            ic = ics[0]
            ok = sam.campaign_start_dates[ic + 1] is None and sam.state_event_dispatchers[ic] is None
            teds = sam.timed_event_dispatchers[ic]
            ends = [t.get_end_date().toordinal() for t in teds] if teds else []
            may.append(ok)
            last.append(max(ends) if ends else -(10**9))
        self._may_terminate = torch.tensor(may, dtype=torch.bool, device=dev)
        self._any_may_terminate = any(may)
        self._last_timed_ord = torch.tensor(last, dtype=torch.int64, device=dev)
        self._residues_possible = bool(any(has_res))
        # crop start dates on the host: CROP_START (which re-initialises the crop) is only sent on
        # steps where some environment sows/emerges
        self._cc_start_host = list(cc_start)
        self._cc_start_np = np.asarray(cc_start, dtype=np.int64)
        return max_amendments, max_crop_days, self._residues_possible

    def crop_spec(self, i):
        return self._crop_specs[i]

    @property
    def end_date(self):
        return max(self.end_dates)

    @property
    def ndays_in_crop_cycle(self):
        return torch.where(self.in_crop_cycle, self.duration, torch.zeros_like(self.duration))

    def __call__(self, day, drv):
        ctx = self.ctx
        o = day.ord  # per-environment date (int64 (N,))
        env = ctx.masks["env"]
        dev = ctx.device

        # crop calendar
        active = self.has_crop & env & (self._cc_ws <= o) & (o < self._cc_we)
        self.duration = torch.where(active & self.in_crop_cycle, self.duration + 1, self.duration)
        start = active & (self._cc_start == o)
        if self.manual_crop_start:
            start = torch.zeros_like(start)
        # signals are always sent with masks (no device sync); the handlers are masked
        self.duration = torch.where(start, torch.zeros_like(self.duration), self.duration)
        self.in_crop_cycle = self.in_crop_cycle | start
        if self.static_control or day.host is None or bool((day.host == self._cc_start_np).any()):
            self._send_signal(signal=signals.crop_start, day=day, mask=start)
        harvest_type = (self._cc_endtype == signals.CROP_END_TYPES.index("harvest")) | (
            self._cc_endtype == signals.CROP_END_TYPES.index("earliest")
        )
        fin_h = active & self.in_crop_cycle & harvest_type & (self._cc_end == o)
        if self.manual_crop_finish:
            fin_h = torch.zeros_like(fin_h)
        fin_m = active & self.in_crop_cycle & (self.duration == self._cc_maxdur)
        finish = fin_h | fin_m
        ftype = torch.full((ctx.n,), -1, dtype=torch.int64, device=dev)
        ftype = torch.where(fin_h, torch.full_like(ftype, signals.FINISH_TYPES.index("harvest")), ftype)
        ftype = torch.where(fin_m, torch.full_like(ftype, signals.FINISH_TYPES.index("max_duration")), ftype)
        self.in_crop_cycle = self.in_crop_cycle & ~finish
        self._send_signal(signal=signals.crop_finish, day=day, mask=finish, finish_type=ftype, crop_delete=True)

        # timed events
        for g in self._timed_groups:
            fire = (g.ords == o.unsqueeze(1)) & env.unsqueeze(1)  # (N, E), <= 1 event per env
            payload = {k: (v * fire).sum(dim=1) for k, v in g.payload.items()}
            self._send_signal(signal=g.signal, mask=fire.any(dim=1), **payload)

        # state events
        for g in self._state_groups:
            if g.group is None:
                g.group = (
                    self.kiosk._engine.var_group(g.event_state) if getattr(self.kiosk, "_engine", None) else "soil"
                )
            if g.group is None:
                continue
            avail = ctx.masks["crop"] if g.group == "crop" else ctx.true()
            win = env & avail & (g.ws <= o) & (o < g.we)
            cur = self.kiosk[g.event_state]
            d = cur.unsqueeze(-1) - g.thr
            sign = (d > 0).long() - (d < 0).long()
            ev = win.unsqueeze(-1) & g.valid
            prev = g.prev
            known = prev != 2
            if g.zero_condition == "falling":
                cond = (prev == 1) & (sign <= 0)
            elif g.zero_condition == "rising":
                cond = (prev == -1) & (sign >= 0)
            else:
                cond = ((prev == 1) & (sign <= 0)) | ((prev == -1) & (sign >= 0))
            fire = ev & known & cond
            g.prev = torch.where(ev, sign, prev)
            for e in range(fire.shape[1]):
                self._send_signal(signal=g.signal, mask=fire[:, e], **{k: v[:, e] for k, v in g.payload.items()})

    def _on_CROP_START(self, mask=None):
        """Crop cycle bookkeeping (duration, for max_duration) for crops started by an action
        (manual_crop_start); a no-op repeat for the calendar's own CROP_START."""
        if mask is None:
            mask = self.ctx.true()
        self.duration = torch.where(mask, torch.zeros_like(self.duration), self.duration)
        self.in_crop_cycle = self.in_crop_cycle | mask

    def _on_CROP_FINISH(self, day, mask=None):
        """Terminate environments whose crop finished and that have nothing left scheduled
        (no next campaign, no active state events, no later timed events)."""
        if mask is None:
            mask = self.ctx.true()
        self.in_crop_cycle = self.in_crop_cycle & ~mask
        if self._residues_possible:
            self._send_signal(
                signal=signals.apply_crop_residues_snomin, mask=mask & self._has_residues, **self._residues
            )
        # terminate envs with nothing scheduled after the crop (precomputed rule, tensor ops)
        tm = mask & self._may_terminate & (self._last_timed_ord <= day.ord)
        if self._any_may_terminate:
            self._send_signal(signal=signals.terminate, mask=tm)

    def __str__(self):
        return f"Batched AgroManager for {self.ctx.n} environments starting {self.start_date}"


def _shift_date(d, years):
    try:
        return d.replace(year=d.year + years)
    except ValueError:  # 29 February -> 28 February
        return d.replace(year=d.year + years, day=28)


def shift_agromanagement(agro, years):
    """Copy of an agromanagement definition with every date shifted by whole ``years``
    (dates appear as campaign keys, crop calendar dates and event table keys)."""
    import datetime as _dt

    if years == 0:
        return agro
    if isinstance(agro, _dt.datetime):
        return _shift_date(agro, years)
    if isinstance(agro, _dt.date):
        return _shift_date(agro, years)
    if isinstance(agro, dict):
        return {shift_agromanagement(k, years): shift_agromanagement(v, years) for k, v in agro.items()}
    if isinstance(agro, (list, tuple)):
        return type(agro)(shift_agromanagement(v, years) for v in agro)
    return agro
