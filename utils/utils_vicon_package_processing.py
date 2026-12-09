"""Per-leg gait-phase tracker for the control loop.

The Vicon PC sends percent_gc (0-1, time since heel strike / stride time) with
a vicon_timestamp from its own clock. The control loop runs at 100 Hz and uses
the newest packet, which is always somewhat old: up to one loop period at a
100 Hz stream, more over Wi-Fi, where packets are sometimes held back for tens
of ms and then delivered in a burst.

GaitPhaseTracker advances the newest phase to the time it is used:
    phase(now) = phase(packet) + rate * (now - time the packet's phase was true)
A new packet always overrides the extrapolation, so heel-strike resets from the
server are followed exactly. Safety limits: the phase never goes past 1.0 (only
the server signals a heel strike) and is never advanced more than
max_extrapolation_s past the packet's own time.

When the packet's phase was true (use_vicon_clock=True, default): its
vicon_timestamp moved onto the Jetson clock. The offset between the two clocks
is unknown, so it is estimated as the lower envelope of (recv_time -
vicon_timestamp): packets that came through without extra delay define it, a
delayed packet then shows up as older than one that was not. The envelope may
rise by at most max_clock_drift s/s, so it follows slow drift between the two
clocks. The fixed part of the delay (minimum network delay) is not seen and not
compensated. The phase rate is also measured on the Vicon clock, so network
jitter does not enter it. use_vicon_clock=False takes the arrival time instead
(the earlier behavior): a packet delivered late is then treated as fresh.
"""

import numpy as np


class GaitPhaseTracker:
	def __init__(
		self,
		rate_alpha: float = 0.2,
		min_rate: float = 0.3,   # strides/s (~3.3 s stride)
		max_rate: float = 3.0,   # strides/s (~0.33 s stride)
		max_extrapolation_s: float = 0.15,
		use_vicon_clock: bool = True,
		max_clock_drift: float = 1e-4,  # s/s (100 ppm), how fast the clock offset may rise
	):
		self.rate_alpha = rate_alpha
		self.min_rate = min_rate
		self.max_rate = max_rate
		self.max_extrapolation_s = max_extrapolation_s
		self.use_vicon_clock = use_vicon_clock
		self.max_clock_drift = max_clock_drift

		self.rate = None          # strides per second (phase units/s)
		self._last_stamp = None   # server timestamp of last packet
		self._raw = 0.0
		self._recv_time = None
		self._valid_at = None     # local time at which self._raw was the true phase
		self._offset = None       # local clock - Vicon clock, lower envelope (s)
		self._offset_time = None  # local time of the last offset update

	def update(self, raw_gc: float, server_stamp: float, recv_time: float, now: float) -> float:
		"""Return the phase estimate in [0, 1] for time `now`.

		raw_gc       latest percent_gc from the server (0-1)
		server_stamp vicon_timestamp of that packet (Vicon PC clock, s)
		recv_time    local time.time() when that packet arrived
		now          local time.time() now
		"""
		raw_gc = float(np.clip(raw_gc, 0.0, 1.0))

		if server_stamp != self._last_stamp:  # new packet
			if self.use_vicon_clock:
				sample = recv_time - server_stamp
				if self._offset is None:
					self._offset = sample
				else:
					self._offset = min(
						self._offset + self.max_clock_drift * (recv_time - self._offset_time), sample)
				self._offset_time = recv_time
				valid_at = server_stamp + self._offset
			else:
				valid_at = recv_time

			if self._last_stamp is not None and self._valid_at is not None:
				dt = (server_stamp - self._last_stamp) if self.use_vicon_clock else (recv_time - self._recv_time)
				d = raw_gc - self._raw
				# Use only forward motion that is not a stall at 1.0 or a wrap.
				if dt > 1e-3 and d > 1e-4:
					inst = d / dt
					if self.min_rate <= inst <= self.max_rate:
						self.rate = inst if self.rate is None else (
							(1 - self.rate_alpha) * self.rate + self.rate_alpha * inst
						)
			self._last_stamp = server_stamp
			self._raw = raw_gc
			self._recv_time = recv_time
			self._valid_at = valid_at

		if self.rate is None or self._valid_at is None:
			return self._raw

		age = float(np.clip(now - self._valid_at, 0.0, self.max_extrapolation_s))
		# Never extrapolate past the end of the stride: the server signals the wrap.
		return float(min(self._raw + self.rate * age, 1.0))
