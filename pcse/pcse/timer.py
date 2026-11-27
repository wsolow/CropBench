# -*- coding: utf-8 -*-
# Copyright (c) 2004-2024 Wageningen Environmental Research, Wageningen-UR
# Allard de Wit (allard.dewit@wur.nl), March 2024
from __future__ import print_function
import datetime

from .base import dispatcher
from .base import AncillaryObject, VariableKiosk
from .traitlets import HasTraits, Instance, Bool, Int, Enum
from . import signals
from . import exceptions as exc
from .util import is_a_dekad, is_a_month, is_a_week


class Timer(AncillaryObject):
    """This class implements a basic timer for use with the WOFOST crop model.
    
    This object implements a simple timer that increments the current time with
    a fixed time-step of one day at each call and returns its value. Moreover,
    it generates OUTPUT signals in daily, dekadal or monthly time-steps that
    can be caught in order to store the state of the simulation for later use.
        
    Initializing the timer::

        timer = Timer(start_date, kiosk, final_date, mconf)
        CurrentDate = timer()
        
    **Signals sent or handled:**
 
        * "OUTPUT": sent when the condition for generating output is True
          which depends on the output type and interval.
 

  """

    start_date = Instance(datetime.date)
    end_date = Instance(datetime.date)
    current_date = Instance(datetime.date)
    time_step = Instance(datetime.timedelta)
    interval_type = Enum(["daily", "weekly", "dekadal", "monthly"])
    output_weekday = Int()
    interval_days = Int()
    generate_output = Bool(False)
    day_counter = Int(0)
    first_call = Bool(True)
    _in_crop_cycle = Bool()

    def __setattr__(self, attr, value):
        if self.has_trait(attr) or attr.startswith("_trait"):
            HasTraits.__setattr__(self, attr, value)
        else:
            object.__setattr__(self, attr, value)

    def initialize(self, kiosk, start_dates, end_dates, mconf, calendar):
        """Per-environment clocks on a shared step counter.

        :param start_dates, end_dates: lists of N dates
        :param calendar: ``BatchCalendar`` for decoding dates on the device
        """
        import torch
        self.kiosk = kiosk
        ctx = kiosk.ctx
        self.calendar = calendar
        self._start_host = [d.toordinal() for d in start_dates]
        self._end_host = [d.toordinal() for d in end_dates]
        self._ord_host = list(self._start_host)
        self._ord = torch.tensor(self._ord_host, dtype=torch.int64, device=ctx.device)
        self._end_ord = torch.tensor(self._end_host, dtype=torch.int64, device=ctx.device)
        self.generate_output = bool(mconf.OUTPUT_VARS)
        if mconf.OUTPUT_INTERVAL.lower() != "daily":
            raise exc.PCSEError("Batched PCSE supports OUTPUT_INTERVAL = 'daily' only")
        self.interval_days = mconf.OUTPUT_INTERVAL_DAYS
        self.time_step = datetime.timedelta(days=1)

    @property
    def end_date(self):
        return datetime.date.fromordinal(max(self._end_host))

    def any_running(self):
        """Host-side: some environment has not reached its end date."""
        return any(o < e for o, e in zip(self._ord_host, self._end_host))

    def current(self):
        from .batch.context import BatchDate
        return BatchDate(self._ord, self.calendar, list(self._ord_host))

    def reset_envs(self, mask_host, start_dates, end_dates):
        """Restart the clocks of the envs in ``mask_host`` (list of bool) at new start dates."""
        import torch
        for i, m in enumerate(mask_host):
            if m:
                self._start_host[i] = start_dates[i].toordinal()
                self._end_host[i] = end_dates[i].toordinal()
                self._ord_host[i] = self._start_host[i]
        dev = self._ord.device
        mt = torch.tensor(mask_host, dtype=torch.bool, device=dev)
        self._ord = torch.where(mt, torch.tensor(self._ord_host, dtype=torch.int64, device=dev), self._ord)
        self._end_ord = torch.tensor(self._end_host, dtype=torch.int64, device=dev)

    def __call__(self):
        if self.first_call is True:
            self.first_call = False
        else:
            self._ord = self._ord + 1
            self._ord_host = [o + 1 for o in self._ord_host]
            self.day_counter += 1

        if self.generate_output and (self.day_counter % self.interval_days) == 0:
            self._send_signal(signal=signals.output)

        # environments that reached their end date terminate (masked, no device sync)
        if any(o >= e for o, e in zip(self._ord_host, self._end_host)):
            self._send_signal(signal=signals.terminate, mask=self._ord >= self._end_ord)

        return self.current(), float(self.time_step.days)


def simple_test():
    "Only used for testing timer routine"

    class Container(object):
        pass

    def on_OUTPUT():
        print("Output generated.")
    
    Start = datetime.date(2000, 1, 1)
    End = datetime.date(2000, 2, 1)
    kiosk = VariableKiosk()
    dispatcher.connect(on_OUTPUT, signal=signals.output,
                       sender=dispatcher.Any)

    mconf = Container()
    mconf.OUTPUT_INTERVAL = "dekadal"
    mconf.OUTPUT_INTERVAL_DAYS = 4
    mconf.OUTPUT_VARS = ["dummy"]

    print("-----------------------------------------")
    print("Dekadal output")
    print("-----------------------------------------")
    timer = Timer(Start, kiosk, End, mconf)
    for i in range(100):
        today = timer()

    print("-----------------------------------------")
    print("Monthly output")
    print("-----------------------------------------")
    mconf.OUTPUT_INTERVAL = "monthly"
    timer = Timer(Start, kiosk, End, mconf)
    for i in range(150):
        today = timer()

    print("-----------------------------------------")
    print("daily output with 4 day intervals")
    print("-----------------------------------------")
    mconf.OUTPUT_INTERVAL = "daily"
    timer = Timer(Start, kiosk, End, mconf)
    for i in range(150):
        today = timer()

if __name__ == '__main__':
    simple_test()
