# -*- coding: utf-8 -*-
# Copyright (c) 2004-2024 Wageningen Environmental Research, Wageningen-UR
# Allard de Wit (allard.dewit@wur.nl), March 2024
from __future__ import print_function
import datetime

from pcse.base import dispatcher
from pcse.base import AncillaryObject, VariableKiosk
from pcse.traitlets import HasTraits, Instance, Bool, Int, Enum
from pcse import signals
from pcse import exceptions as exc
from pcse.util import is_a_dekad, is_a_month, is_a_week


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

        Host side, the clocks are NumPy arrays of offsets (``ord = ord0 + step``), so the daily
        bookkeeping is O(1): no Python loops over the environments.

        :param start_dates, end_dates: lists of N dates
        :param calendar: ``BatchCalendar`` for decoding dates on the device
        """
        import numpy as np
        import torch
        self.kiosk = kiosk
        ctx = kiosk.ctx
        self.calendar = calendar
        self.static_control = False      # CUDA graph mode: send masked signals every step
        self._step = 0
        self._ord0 = np.array([d.toordinal() for d in start_dates], dtype=np.int64)
        self._end = np.array([d.toordinal() for d in end_dates], dtype=np.int64)
        self._update_bounds()
        self._ord = torch.tensor(self._ord0, dtype=torch.int64, device=ctx.device)
        self._end_ord = torch.tensor(self._end, dtype=torch.int64, device=ctx.device)
        self.generate_output = bool(mconf.OUTPUT_VARS)
        if mconf.OUTPUT_INTERVAL.lower() != "daily":
            raise exc.PCSEError("Batched PCSE supports OUTPUT_INTERVAL = 'daily' only")
        self.interval_days = mconf.OUTPUT_INTERVAL_DAYS
        self.time_step = datetime.timedelta(days=1)

    def _update_bounds(self):
        rem = self._end - self._ord0            # step at which each env reaches its end date
        self._first_end_step = int(rem.min())
        self._last_end_step = int(rem.max())

    @property
    def ords_host(self):
        """Current per-env ordinals on the host (NumPy array)."""
        return self._ord0 + self._step

    @property
    def end_date(self):
        return datetime.date.fromordinal(int(self._end.max()))

    def any_running(self):
        """Host-side: some environment has not reached its end date (O(1))."""
        return self._step < self._last_end_step

    def current(self):
        from pcse.batch.context import BatchDate
        return BatchDate(self._ord, self.calendar, self.ords_host)

    def reset_envs(self, mask_host, start_dates, end_dates):
        """Restart the clocks of the envs in ``mask_host`` (bool array) at new start dates."""
        import numpy as np
        import torch
        m = np.asarray(mask_host, dtype=bool)
        new0 = np.array([d.toordinal() for d in start_dates], dtype=np.int64) - self._step
        self._ord0 = np.where(m, new0, self._ord0)
        self._end = np.where(m, np.array([d.toordinal() for d in end_dates], dtype=np.int64), self._end)
        self._update_bounds()
        dev = self._ord.device
        mt = torch.as_tensor(m, device=dev)
        self._ord = torch.where(mt, torch.as_tensor(self._ord0 + self._step, device=dev), self._ord)
        self._end_ord = torch.as_tensor(self._end, device=dev)

    def __call__(self):
        if self.first_call is True:
            self.first_call = False
        else:
            self._ord = self._ord + 1
            self._step += 1
            self.day_counter += 1

        if self.generate_output and (self.day_counter % self.interval_days) == 0:
            self._send_signal(signal=signals.output)

        # environments that reached their end date terminate (masked, no device sync)
        if self.static_control or self._step >= self._first_end_step:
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
