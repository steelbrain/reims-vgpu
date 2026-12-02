"""Host end of the usbredir 0.7 protocol for the iPad's development interfaces."""

from concurrent.futures import ThreadPoolExecutor
from enum import IntEnum
import struct
from threading import Event, Lock, Thread
import time


class Op(IntEnum):
    HELLO = 0
    CONNECT = 1
    DISCONNECT = 2
    RESET = 3
    INTERFACES = 4
    ENDPOINTS = 5
    SET_CONFIG = 6
    GET_CONFIG = 7
    CONFIG = 8
    SET_ALT = 9
    GET_ALT = 10
    ALT = 11
    START_INTERRUPT = 15
    STOP_INTERRUPT = 16
    INTERRUPT_STATUS = 17
    CANCEL = 21
    CONTROL = 100
    BULK = 101
    INTERRUPT = 103


SHORT = struct.Struct("<III")  # Initial hello uses 32-bit IDs.
HEADER = struct.Struct("<IIQ")
CONTROL = struct.Struct("<BBBBHHH")
BULK = struct.Struct("<BBHIH")
INTERRUPT = struct.Struct("<BBH")
# Device version, endpoint packet sizes, 64-bit IDs and 32-bit bulk lengths.
CAPABILITIES = 0x72
MAX_TRANSFER = 16 << 20
MAX_PENDING_BYTES = 32 << 20


def receive(peer, size, stopped):
    buf = bytearray()
    while len(buf) < size:
        if stopped():
            raise EOFError
        try:
            part = peer.recv(size - len(buf))
        except TimeoutError:
            continue
        if not part:
            raise EOFError
        buf.extend(part)
    return bytes(buf)


class Session:
    def __init__(self, peer, device):
        self.peer = peer
        self.device = device
        self.pending = {}
        self.queued_bytes = 0
        self.workers = {}
        self.interrupts = {}
        self.lock = Lock()
        self.writes = Lock()
        self.closed = Event()

    def send(self, op, seq, payload=b""):
        with self.writes:
            self.peer.sendall(HEADER.pack(op, len(payload), seq) + payload)

    def topology(self):
        interfaces, endpoints = self.device.layout()
        kinds = bytearray([255] * 32)
        owners = bytearray([255] * 32)
        intervals = bytearray(32)
        sizes = [0] * 32
        for slot in (0, 16):
            kinds[slot] = 0
            sizes[slot] = self.device.descriptor[7]
        for address, kind, interval, interface, size in endpoints:
            slot = (address & 15) + (16 if address & 0x80 else 0)
            kinds[slot], intervals[slot], owners[slot], sizes[slot] = kind, interval, interface, size
        self.send(Op.ENDPOINTS, 0, kinds + intervals + owners + struct.pack("<32H", *sizes))
        columns = [bytearray(32) for _ in range(4)]
        for i, values in enumerate(interfaces):
            for column, value in zip(columns, values):
                column[i] = value
        self.send(Op.INTERFACES, 0, struct.pack("<I", len(interfaces)) + b"".join(columns))

    def announce(self):
        self.topology()
        desc = self.device.descriptor
        identity = bytes([self.device.speed]) + desc[4:7] + desc[8:14]
        self.send(Op.CONNECT, 0, identity)

    def dispatch(self, op, seq, body):
        if op in (Op.CONTROL, Op.BULK, Op.INTERRUPT):
            self.submit(op, seq, body)
        elif op == Op.CANCEL:
            with self.lock:
                if seq in self.pending:
                    self.pending[seq].set()
        elif op in (Op.GET_CONFIG, Op.SET_CONFIG, Op.GET_ALT, Op.SET_ALT):
            self.configure(op, seq, body)
        elif op in (Op.START_INTERRUPT, Op.STOP_INTERRUPT):
            endpoint, = struct.unpack("B", body)
            self.interrupt(op, seq, endpoint)
        elif op == Op.RESET:
            # Cycling this iPad's physical port loses configuration 5. Drop
            # queued endpoint I/O; the guest will select the USB settings again.
            self.cancel_all()
        else:
            raise ValueError(f"unsupported usbredir packet {op}")

    def configure(self, op, seq, body):
        dev = self.device
        if op in (Op.SET_CONFIG, Op.GET_CONFIG):
            status = 0
            if op == Op.SET_CONFIG:
                config, = struct.unpack("B", body)
                try:
                    dev.control((0, 9, config, 0, 0), b"")
                    self.topology()
                except (ValueError, OSError):
                    status = 4
            self.send(Op.CONFIG, seq, bytes((status, dev.config)))
        else:
            status = 0
            if op == Op.SET_ALT:
                index, alt = struct.unpack("BB", body)
                try:
                    dev.control((1, 11, alt, index, 0), b"")
                    self.topology()
                except (ValueError, OSError):
                    status = 4
            else:
                index, = struct.unpack("B", body)
            self.send(Op.ALT, seq, bytes((status, index, dev.alternates.get(index, 0))))

    def submit(self, op, seq, body):
        fmt = {Op.CONTROL: CONTROL, Op.BULK: BULK, Op.INTERRUPT: INTERRUPT}[op]
        fields = list(fmt.unpack_from(body))
        endpoint = fields[0]
        if endpoint & 0x70 or (op != Op.CONTROL and endpoint & 15 == 0):
            raise ValueError("invalid USB endpoint")
        if op == Op.CONTROL:
            _, request, kind, _, value, index, length = fields
            if endpoint != (kind & 0x80):
                raise ValueError("inconsistent control direction")
            setup = (kind, request, value, index, length)
        elif op == Op.BULK:
            length = fields[2] | fields[4] << 16
            if fields[3]:
                raise ValueError("bulk streams are unavailable on this iPad")
            setup = None
        else:
            length = fields[2]
            setup = None
        incoming = bool(endpoint & 0x80)
        data = body[fmt.size:]
        if length > MAX_TRANSFER or len(data) != (0 if incoming else length):
            raise ValueError("invalid USB transfer length")
        with self.lock:
            if seq in self.pending or len(self.pending) >= 256 or self.queued_bytes + length > MAX_PENDING_BYTES:
                raise ValueError("usbredir transfer queue limit or duplicate ID")
            cancelled = self.pending[seq] = Event()
            self.queued_bytes += length
        slot = 0 if op == Op.CONTROL else endpoint
        if slot not in self.workers:
            self.workers[slot] = ThreadPoolExecutor(max_workers=1)

        def complete():
            actual = status = 0
            payload = b""
            try:
                if not cancelled.is_set():
                    result = (self.device.control(setup, data) if setup is not None
                              else self.device.transfer(endpoint, length, data, 0, cancelled))
                    actual = len(result) if incoming else result
                    if actual < 0 or actual > length:
                        raise ValueError("invalid completion size")
                    if incoming:
                        payload = result
            except (OSError, ValueError, NotImplementedError):
                status, actual, payload = 4, 0, b""  # STALL
            with self.lock:
                try:
                    if cancelled.is_set():
                        status, actual, payload = 1, 0, b""
                    if op == Op.CONTROL:
                        fields[3], fields[6] = status, actual
                    elif op == Op.BULK:
                        fields[1], fields[2], fields[4] = status, actual & 0xffff, actual >> 16
                    else:
                        fields[1], fields[2] = status, actual
                    if not self.closed.is_set():
                        self.send(op, seq, fmt.pack(*fields) + payload)
                except OSError:
                    self.closed.set()
                finally:
                    del self.pending[seq]
                    self.queued_bytes -= length
        self.workers[slot].submit(complete)

    def interrupt(self, op, seq, address):
        previous = self.interrupts.pop(address, None)
        if previous:
            previous[0].set()
            previous[1].join()
        if op == Op.STOP_INTERRUPT:
            self.send(Op.INTERRUPT_STATUS, seq, bytes((0, address)))
            return
        _, endpoints = self.device.layout()
        length = next((size for ep, kind, _, _, size in endpoints
                       if ep == address and kind == 3 and ep & 0x80), 0)
        if not length:
            self.send(Op.INTERRUPT_STATUS, seq, bytes((2, address)))
            return
        stop = Event()
        def read():
            try:
                while not stop.is_set():
                    data = self.device.transfer(address, length, b"", 0, stop)
                    if not stop.is_set():
                        self.send(Op.INTERRUPT, 0, INTERRUPT.pack(address, 0, len(data)) + data)
            except (OSError, ValueError):
                if not stop.is_set() and not self.closed.is_set():
                    try:
                        self.send(Op.INTERRUPT_STATUS, 0, bytes((3, address)))
                    except OSError:
                        self.closed.set()
        thread = Thread(target=read, name=f"iPad interrupt {address:02x}")
        self.interrupts[address] = stop, thread
        self.send(Op.INTERRUPT_STATUS, seq, bytes((0, address)))
        thread.start()

    def cancel_all(self):
        with self.lock:
            for cancel in self.pending.values():
                cancel.set()
        for stop, thread in self.interrupts.values():
            stop.set()
            thread.join()
        self.interrupts.clear()

    def close(self):
        self.closed.set()
        self.cancel_all()
        for worker in self.workers.values():
            worker.shutdown(wait=True, cancel_futures=True)


def serve(peer, device, stopped):
    session = Session(peer, device)
    try:
        # QEMU and the host both send hello using the old 12-byte header first.
        peer.sendall(SHORT.pack(Op.HELLO, 68, 0) + struct.pack("<64sI", b"reims-ctl", CAPABILITIES))
        deadline = time.monotonic() + 15
        def expired():
            return stopped() or time.monotonic() >= deadline
        op, size, seq = SHORT.unpack(receive(peer, SHORT.size, expired))
        if op != Op.HELLO or seq or not 68 <= size <= 256 or size % 4:
            raise ValueError("invalid usbredir hello")
        hello = receive(peer, size, expired)
        caps = struct.unpack_from("<I", hello, 64)[0]
        if caps & CAPABILITIES != CAPABILITIES:
            raise ValueError("QEMU lacks required usbredir capabilities")
        session.announce()
        def finished():
            return session.closed.is_set() or stopped()
        while True:
            op, length, seq = HEADER.unpack(receive(peer, HEADER.size, finished))
            if length > MAX_TRANSFER + 16:
                raise ValueError("usbredir packet exceeds maximum size")
            session.dispatch(op, seq, receive(peer, length, finished))
    except (EOFError, ConnectionError):
        pass
    finally:
        session.close()
