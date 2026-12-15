"""区分物理结局、积分停止与无法识别的归属。"""

from enum import StrEnum


class TerminalReason(StrEnum):
    OBSERVED = "observed"
    COLLISION = "collision"
    LOST = "lost"
    DOMAIN_EXIT = "domain_exit"
    DURATION = "duration"
    STATIONARY = "stationary"
    DATA_MISSING = "data_missing"
    UNKNOWN = "unknown"

