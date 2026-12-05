"""SQLAlchemy persistence. SQLite by default; set DATABASE_URL for PostgreSQL."""
from __future__ import annotations

import json
from datetime import datetime, timezone

from sqlalchemy import Integer, String, Text, create_engine, delete, func, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column


class Base(DeclarativeBase):
    pass


class Bond(Base):
    __tablename__ = "bonds"
    bond_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    observation_date: Mapped[str] = mapped_column(String(10), primary_key=True)
    source: Mapped[str] = mapped_column(String(16), index=True)
    payload: Mapped[str] = mapped_column(Text)


class ValuationLog(Base):
    __tablename__ = "valuations"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[str] = mapped_column(String(32))
    bond_id: Mapped[str] = mapped_column(String(64), index=True)
    payload: Mapped[str] = mapped_column(Text)


class Database:
    def __init__(self, url: str):
        args = {"check_same_thread": False, "timeout": 30} if url.startswith("sqlite") else {}
        self.engine = create_engine(url, connect_args=args)
        Base.metadata.create_all(self.engine)

    def upsert_bonds(self, records: list[dict], source: str) -> None:
        with Session(self.engine) as s, s.begin():
            for r in records:
                s.merge(Bond(bond_id=r["bond_id"], observation_date=r["observation_date"],
                             source=source, payload=json.dumps(r)))

    def count_bonds(self) -> int:
        with Session(self.engine) as s:
            return s.scalar(select(func.count(func.distinct(Bond.bond_id)))) or 0

    def latest_bonds(self, limit: int = 100, offset: int = 0, search: str | None = None,
                     source: str | None = None) -> list[dict]:
        latest = select(Bond.bond_id, func.max(Bond.observation_date).label("d")).group_by(Bond.bond_id).subquery()
        q = select(Bond).join(latest, (Bond.bond_id == latest.c.bond_id) & (Bond.observation_date == latest.c.d))
        if search:
            q = q.where(Bond.bond_id.contains(search, autoescape=True))
        if source:
            q = q.where(Bond.source == source)
        with Session(self.engine) as s:
            rows = s.scalars(q.order_by(Bond.bond_id).limit(limit).offset(offset)).all()
            return [{**json.loads(r.payload), "source": r.source} for r in rows]

    def get_bond(self, bond_id: str) -> dict | None:
        q = select(Bond).where(Bond.bond_id == bond_id).order_by(Bond.observation_date.desc()).limit(1)
        with Session(self.engine) as s:
            r = s.scalars(q).first()
            return {**json.loads(r.payload), "source": r.source} if r else None

    def log_valuations(self, results: list[dict]) -> None:
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with Session(self.engine) as s, s.begin():
            s.add_all([ValuationLog(created_at=now, bond_id=r["bond_id"], payload=json.dumps(r))
                       for r in results if "error" not in r])

    def recent_valuations(self, limit: int = 20) -> list[dict]:
        with Session(self.engine) as s:
            rows = s.scalars(select(ValuationLog).order_by(ValuationLog.id.desc()).limit(limit)).all()
            return [{"created_at": r.created_at, **json.loads(r.payload)} for r in rows]

    def clear(self) -> None:
        with Session(self.engine) as s, s.begin():
            s.execute(delete(Bond))
            s.execute(delete(ValuationLog))
