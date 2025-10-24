from sqlalchemy import Column, Integer, String, LargeBinary, DateTime, ForeignKey
from sqlalchemy.orm import declarative_base, relationship, sessionmaker
from sqlalchemy import create_engine
import datetime
import pickle

Base = declarative_base()

class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, nullable=False)
    encoding = Column(LargeBinary, nullable=False)  # pickle serialized numpy array
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

class Attendance(Base):
    __tablename__ = "attendances"
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey('users.id'), nullable=True)
    user = relationship('User')
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)
    note = Column(String, nullable=True)

# DB setup
engine = create_engine('sqlite:///./face_attendance.db', connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def init_db():
    Base.metadata.create_all(bind=engine)

# helper functions to store/retrieve encodings
import numpy as np

def serialize_encoding(enc: np.ndarray) -> bytes:
    return pickle.dumps(enc)

def deserialize_encoding(blob: bytes) -> np.ndarray:
    return pickle.loads(blob)