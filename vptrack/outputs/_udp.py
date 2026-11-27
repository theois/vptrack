from __future__ import annotations

import ipaddress
import socket


class UDPSender:
    def __init__(self, host: str, port: int, ttl: int = 8):
        self.addr = (host, int(port))
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        ip = ipaddress.ip_address(socket.gethostbyname(host))
        if ip.is_multicast:
            self.sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, ttl)
        elif str(ip).endswith(".255"):
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)

    def send(self, data: bytes) -> None:
        try:
            self.sock.sendto(data, self.addr)
        except OSError:
            pass   # network hiccups must never stop tracking
