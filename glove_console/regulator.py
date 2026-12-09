"""Serial link to the 32-regulator station for one outlet, and a simulated station with the same interface.

Firmware vc2 (github.com/kyrixn/giga-regulator-control), voltage mode, 115200 baud, one command per line:
`valve,mV` (reply `OK: V28=...`), `valve,off`, `s` (all valves off), `p` (`PONG`), `a` (every AD7606 channel,
`ADC seq=N C0=raw(volts) ...`; channel N reads regulator N's analog output, same mapping kPa = V × 60 − 100).
While the station's touchscreen is in STANDALONE mode the firmware ignores serial commands, `s` included; the
reader flags this from the firmware's mode messages.

ADC polling (`a`): every 1 / adc_hz s on a fixed schedule, adc_hz = config.ADC_HZ (20 Hz) normally. A glove test
raises it (O13, CO13-1; console.test_start) and sets adc_sink, which gets every reply (time received, seq, kPa of
the outlet). At a raised rate only one request is out at a time (the next one waits for the reply, or ADC_TIMEOUT_S;
CO13-2): a station that cannot answer that fast is polled as fast as it answers, and requests never pile up in
front of the valve commands and `s`. The achieved rate is what the replies show (console: meta 'glovetest').
"""

import re
import threading
import time

import numpy as np

from glove_console import config as C

ADC_RE = re.compile(r'C(\d+)=-?\d+\((-?[\d.]+)V\)')
SEQ_RE = re.compile(r'ADC\s+seq=(\d+)')
ADC_TIMEOUT_S = 0.25                  # raised rate: a request not answered after this -> the next one is sent anyway
NO_PYSERIAL = r'缺少 pyserial：.venv\Scripts\pip install pyserial'    # shown on the page (O12)


def _serial():
    """The pyserial package; a missing one raises with the install command (requirements.txt, O12)."""
    try:
        import serial
        import serial.tools.list_ports
    except ImportError as e:
        raise RuntimeError(NO_PYSERIAL) from e
    return serial


def list_ports():
    return [{'device': p.device, 'description': p.description} for p in _serial().tools.list_ports.comports()]


class _AdcPolling:
    """ADC polling shared by the station and the simulated one: _request_adc() sends one request, _on_adc() takes
    a reply."""

    def _init_adc(self):
        self.adc_hz, self.adc_sink, self.adc_n = C.ADC_HZ, None, 0
        self.adc_reply = threading.Event()                            # the last request answered
        self.adc_reply.set()
        threading.Thread(target=self._adc_loop, daemon=True).start()

    def _adc_loop(self):
        nxt = time.perf_counter()
        while self.alive:
            hz = max(float(self.adc_hz), 1.0)
            if self.poll_adc:
                if hz > C.ADC_HZ and not self.adc_reply.is_set():     # raised rate: one request at a time (CO13-2)
                    self.adc_reply.wait(ADC_TIMEOUT_S)
                    nxt = max(nxt, time.perf_counter())               # the schedule restarts from the late reply
                self.adc_reply.clear()
                self._request_adc()
            nxt += 1.0 / hz
            time.sleep(max(0.0, nxt - time.perf_counter()))
            if time.perf_counter() - nxt > 0.5:
                nxt = time.perf_counter()

    def _on_adc(self, now, seq, kpa):
        if kpa is not None:
            self.measured, self.measured_t = kpa, now
        self.adc_n += 1
        self.adc_reply.set()
        sink = self.adc_sink
        if sink is not None:
            sink(now, seq, kpa)


class Regulator(_AdcPolling):
    sim = False

    def __init__(self, port, outlet=C.OUTLET, log=print):
        serial = _serial()
        self.port, self.outlet, self.log = port, outlet, log
        self.ser = serial.Serial(port, C.BAUD, timeout=0.05, write_timeout=0.2)
        self.lock = threading.Lock()
        self.alive, self.standalone, self.poll_adc = True, False, True
        self.measured, self.measured_t, self.last_rx, self.last_pong = None, 0.0, 0.0, 0.0
        self.mv = None                                                # last command sent (None = off)
        threading.Thread(target=self._read_loop, daemon=True).start()
        self._init_adc()

    def _write(self, cmd):
        try:
            with self.lock:
                self.ser.write(f'{cmd}\n'.encode())
            return True
        except Exception as e:                                        # unplugged, port gone
            if self.alive:
                self.log(f'[serial] write failed: {e}')
            self.alive = False
            return False

    def _request_adc(self):
        self._write('a')

    def set_kpa(self, kpa):
        mv = C.kpa_to_mv(float(np.clip(kpa, 0.0, C.HARD_MAX_KPA)))
        if self._write(f'{self.outlet},{mv}'):
            self.mv = mv
        return mv

    def off(self):
        self._write(f'{self.outlet},off')
        self.mv = None

    def estop(self):
        ok = self._write('s')
        self.mv = None
        return ok

    def ping(self):
        return self._write('p')

    def close(self):
        self.off()
        time.sleep(0.05)
        self.alive = False
        try:
            self.ser.close()
        except Exception:
            pass

    def _read_loop(self):
        buf = b''
        while self.alive:
            try:                                                      # one byte (or the timeout), then all waiting:
                chunk = self.ser.read(max(1, self.ser.in_waiting))    # each line timed when it arrives (O13)
            except Exception as e:
                self.log(f'[serial] read failed: {e}')
                self.alive = False
                break
            if not chunk:
                continue
            buf += chunk
            *lines, buf = buf.split(b'\n')
            for raw in lines:
                self._handle(raw.decode('utf-8', 'ignore').strip())

    def _handle(self, line):
        if not line:
            return
        now = time.time()
        self.last_rx = now
        if line.startswith('ADC'):
            kpa = None
            for ch, v in ADC_RE.findall(line):
                if int(ch) == self.outlet:
                    kpa = float(v) * 60.0 - 100.0
            m = SEQ_RE.match(line)
            self._on_adc(now, int(m.group(1)) if m else None, kpa)
            return
        if line.startswith('OK:'):
            return
        if line.startswith('PONG'):
            self.last_pong = now
            self.log(f'[station] {line}')
            return
        if line.startswith('STANDALONE'):
            self.standalone = True
        elif line.startswith('MONITOR'):
            self.standalone = False
        self.log(f'[station] {line}')


class SimRegulator(_AdcPolling):
    """Stand-in station: the outlet follows the command with a first-order lag (τ 0.12 s) plus 0.3 kPa noise; an ADC
    request is answered with the current measurement after adc_delay s (0: at once)."""
    sim = True
    adc_delay = 0.0

    def __init__(self, port='simulated', outlet=C.OUTLET, log=print):
        self.port, self.outlet, self.log = port, outlet, log
        self.alive, self.standalone, self.poll_adc = True, False, True
        self.mv, self.measured, self.measured_t, self.last_pong = None, 0.0, time.time(), 0.0
        self.last_rx = time.time()
        self._p, self._seq = 0.0, 0
        threading.Thread(target=self._plant, daemon=True).start()
        self._init_adc()
        self.log('[sim] simulated station ready')

    def _plant(self):
        rng = np.random.default_rng(0)
        while self.alive:
            target = 0.0 if self.mv is None else max(C.mv_to_kpa(self.mv), 0.0)
            self._p += (target - self._p) * (1 - np.exp(-0.01 / 0.12))
            self.measured, self.measured_t = self._p + rng.normal(0, 0.3), time.time()
            self.last_rx = self.measured_t
            time.sleep(0.01)

    def _request_adc(self):
        if getattr(self, 'silent', False):                            # check_online's silent station: no reply
            return
        self._seq += 1
        seq = self._seq

        def reply():
            if self.alive and not getattr(self, 'silent', False):
                now = time.time()
                self.last_rx = now
                self._on_adc(now, seq, self.measured)
        if self.adc_delay > 0:
            threading.Timer(self.adc_delay, reply).start()
        else:
            reply()

    def set_kpa(self, kpa):
        self.mv = C.kpa_to_mv(float(np.clip(kpa, 0.0, C.HARD_MAX_KPA)))
        return self.mv

    def off(self):
        self.mv = None

    def estop(self):
        self.mv = None
        self.log('[sim] EMERGENCY STOP - All valves OFF')
        return True

    def ping(self):
        self.last_pong = time.time()
        self.log('[sim] PONG')
        return True

    def close(self):
        self.mv = None
        self.alive = False
