from enum import StrEnum


class Role(StrEnum):
    ADMIN = 'admin'
    ANALYST = 'analyst'
    VIEWER = 'viewer'


class RunStatus(StrEnum):
    COMPLETED = 'completed'
    FAILED = 'failed'
    SCORING = 'scoring'
    SIGNED = 'signed'


class Decision(StrEnum):
    APPROVED = 'approved'
    REJECTED = 'rejected'
