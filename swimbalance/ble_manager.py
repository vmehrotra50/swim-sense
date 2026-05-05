import asyncio
import struct
import threading
import math
import time
import queue
from dataclasses import dataclass, field
from typing import Optional, Callable

try:
    from bleak import BleakScanner, BleakClient
    BLEAK_AVAILABLE = True
except ImportError:
    BLEAK_AVAILABLE = False

SERVICE_UUID = "4fafc201-1fb5-459e-8fcc-c5c9c331914b"
CHARACTERISTIC_UUID = "beb5483e-36e1-4688-b7f5-ea07361b26a8"

DEVICE_NAME_LEFT = "SwimBalance-L"
DEVICE_NAME_RIGHT = "SwimBalance-R"

ACCEL_SCALE = 4096.0
GYRO_SCALE = 65.5


@dataclass
class IMUPacket:
    hand: str
    timestamp_ms: int
    accel_x: float
    accel_y: float
    accel_z: float
    gyro_x: float
    gyro_y: float
    gyro_z: float
    battery_percent: int
    sequence: int


def parse_packet(data: bytes, hand: str) -> Optional[IMUPacket]:
    if len(data) < 20:
        return None

    timestamp_ms = struct.unpack_from("<I", data, 0)[0]
    raw_ax, raw_ay, raw_az = struct.unpack_from("<hhh", data, 4)
    raw_gx, raw_gy, raw_gz = struct.unpack_from("<hhh", data, 10)
    battery = data[18]
    seq = data[19]

    return IMUPacket(
        hand=hand,
        timestamp_ms=timestamp_ms,
        accel_x=raw_ax / ACCEL_SCALE,
        accel_y=raw_ay / ACCEL_SCALE,
        accel_z=raw_az / ACCEL_SCALE,
        gyro_x=raw_gx / GYRO_SCALE,
        gyro_y=raw_gy / GYRO_SCALE,
        gyro_z=raw_gz / GYRO_SCALE,
        battery_percent=battery,
        sequence=seq,
    )


@dataclass
class DeviceState:
    connected: bool = False
    battery: int = 0
    address: Optional[str] = None
    last_packet: Optional[IMUPacket] = None


class BLEManager:
    def __init__(self, data_queue: queue.Queue):
        self.data_queue = data_queue
        self.left = DeviceState()
        self.right = DeviceState()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._left_client: Optional[object] = None
        self._right_client: Optional[object] = None
        self._running = False

    def start(self):
        if not BLEAK_AVAILABLE:
            raise RuntimeError("bleak library not installed")
        self._running = True
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._loop:
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread:
            self._thread.join(timeout=5)

    def _run_loop(self):
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        self._loop.run_until_complete(self._manage_connections())

    async def _manage_connections(self):
        while self._running:
            try:
                if not self.left.connected or not self.right.connected:
                    await self._scan_and_connect()
                await asyncio.sleep(2)
            except Exception as e:
                print(f"BLE error: {e}")
                await asyncio.sleep(3)

    async def _scan_and_connect(self):
        devices = await BleakScanner.discover(timeout=3)
        for device in devices:
            name = device.name or ""
            if name == DEVICE_NAME_LEFT and not self.left.connected:
                self.left.address = device.address
                asyncio.ensure_future(self._connect_device("L", device.address))
            elif name == DEVICE_NAME_RIGHT and not self.right.connected:
                self.right.address = device.address
                asyncio.ensure_future(self._connect_device("R", device.address))

    async def _connect_device(self, hand: str, address: str):
        state = self.left if hand == "L" else self.right
        try:
            client = BleakClient(address, disconnected_callback=lambda c: self._on_disconnect(hand))
            await client.connect()
            state.connected = True

            if hand == "L":
                self._left_client = client
            else:
                self._right_client = client

            def callback(sender, data):
                packet = parse_packet(bytes(data), hand)
                if packet:
                    state.last_packet = packet
                    state.battery = packet.battery_percent
                    self.data_queue.put(packet)

            await client.start_notify(CHARACTERISTIC_UUID, callback)

            while self._running and client.is_connected:
                await asyncio.sleep(1)

        except Exception as e:
            print(f"Connection error ({hand}): {e}")
            state.connected = False

    def _on_disconnect(self, hand: str):
        state = self.left if hand == "L" else self.right
        state.connected = False
        state.last_packet = None
        print(f"Device {hand} disconnected")


class MockBLEManager:
    def __init__(self, data_queue: queue.Queue):
        self.data_queue = data_queue
        self.left = DeviceState(connected=True, battery=85)
        self.right = DeviceState(connected=True, battery=92)
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._seq_l = 0
        self._seq_r = 0
        self._start_time = 0.0

    def start(self):
        self._running = True
        self._start_time = time.time()
        self._thread = threading.Thread(target=self._generate_data, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)

    def _generate_data(self):
        buf_l: list = []
        buf_r: list = []

        while self._running:
            elapsed = time.time() - self._start_time
            t_ms = int(elapsed * 1000)

            freq_l = 0.8
            freq_r = 0.82

            phase_l = 2 * math.pi * freq_l * elapsed
            phase_r = 2 * math.pi * freq_r * elapsed

            noise = 0.05 * math.sin(13.7 * elapsed) + 0.03 * math.sin(27.1 * elapsed)

            stroke_l = max(0.0, math.sin(phase_l))
            mag_l = 1.0 + 1.8 * stroke_l + noise
            pkt_l = IMUPacket(
                hand="L", timestamp_ms=t_ms,
                accel_x=mag_l * 0.7, accel_y=mag_l * 0.5, accel_z=mag_l * 0.3 + 1.0,
                gyro_x=50 * math.sin(phase_l), gyro_y=30 * math.cos(phase_l), gyro_z=10.0,
                battery_percent=max(0, 85 - int(elapsed / 60)),
                sequence=self._seq_l % 256,
            )
            self._seq_l += 1

            stroke_r = max(0.0, math.sin(phase_r))
            mag_r = 1.0 + 1.6 * stroke_r + noise
            pkt_r = IMUPacket(
                hand="R", timestamp_ms=t_ms,
                accel_x=mag_r * 0.7, accel_y=mag_r * 0.5, accel_z=mag_r * 0.3 + 1.0,
                gyro_x=50 * math.sin(phase_r), gyro_y=30 * math.cos(phase_r), gyro_z=10.0,
                battery_percent=max(0, 92 - int(elapsed / 60)),
                sequence=self._seq_r % 256,
            )
            self._seq_r += 1

            cycle_pos_l = (phase_l % (2 * math.pi)) / (2 * math.pi)
            cycle_pos_r = (phase_r % (2 * math.pi)) / (2 * math.pi)

            underwater_l = 0.1 < cycle_pos_l < 0.5
            underwater_r = 0.1 < cycle_pos_r < 0.5

            self.left.connected = not underwater_l
            self.right.connected = not underwater_r

            if underwater_l:
                buf_l.append(pkt_l)
            else:
                for buffered_pkt in buf_l:
                    self.data_queue.put(buffered_pkt)
                buf_l.clear()
                self.left.last_packet = pkt_l
                self.left.battery = pkt_l.battery_percent
                self.data_queue.put(pkt_l)

            if underwater_r:
                buf_r.append(pkt_r)
            else:
                for buffered_pkt in buf_r:
                    self.data_queue.put(buffered_pkt)
                buf_r.clear()
                self.right.last_packet = pkt_r
                self.right.battery = pkt_r.battery_percent
                self.data_queue.put(pkt_r)

            time.sleep(0.02)
