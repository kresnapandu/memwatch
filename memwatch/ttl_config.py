import copy
import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Optional


class MemoryCategory(str, Enum):
    """Kategori memory dengan karakteristik staleness berbeda."""
    EMPLOYMENT = "employment"       # pekerjaan, jabatan, perusahaan
    LOCATION = "location"           # alamat, kota, negara
    CONTACT = "contact"             # nomor telp, email
    PREFERENCE = "preference"       # preferensi, kesukaan
    RELATIONSHIP = "relationship"   # status hubungan, keluarga
    SKILL = "skill"                 # kemampuan, keahlian
    BELIEF = "belief"               # opini, pandangan
    FACT = "fact"                   # fakta objektif yang jarang berubah
    GENERAL = "general"             # default


@dataclass
class CategoryTTL:
    """TTL dan decay config untuk satu kategori."""
    half_life_days: float       # berapa hari sampai freshness = 0.5
    min_freshness: float        # batas bawah — di bawah ini, auto-expire
    decay_factor: float         # faktor decay per hari (0 < x < 1)
    description: str

    @staticmethod
    def decay_for_half_life(days: float) -> float:
        """Decay factor per hari sehingga decay_factor ** days == 0.5."""
        if days <= 0:
            raise ValueError(f"half_life_days must be positive, got {days}")
        return float(0.5 ** (1.0 / days))

    @property
    def effective_half_life(self) -> float:
        """Half-life (hari) yang benar-benar dihasilkan decay_factor."""
        return float(math.log(0.5) / math.log(self.decay_factor))


# Nilai ini berdasarkan riset MemoryBank (Ebbinghaus curve) dan
# Stanford Generative Agents paper tentang memory decay
DEFAULT_TTL_CONFIG: Dict[MemoryCategory, CategoryTTL] = {
    MemoryCategory.EMPLOYMENT: CategoryTTL(
        half_life_days=180,     # pekerjaan berubah rata-rata tiap 2-3 tahun
        min_freshness=0.15,
        decay_factor=0.9962,    # decay ~0.38% per hari
        description="Job title, employer, work location"
    ),
    MemoryCategory.LOCATION: CategoryTTL(
        half_life_days=365,     # orang pindah rata-rata tiap 3-5 tahun
        min_freshness=0.20,
        decay_factor=0.9981,
        description="Home address, city, country"
    ),
    MemoryCategory.CONTACT: CategoryTTL(
        half_life_days=730,     # kontak berubah jarang
        min_freshness=0.25,
        decay_factor=0.9990,
        description="Phone number, email, social handles"
    ),
    MemoryCategory.PREFERENCE: CategoryTTL(
        half_life_days=365,     # preferensi relatif stabil tapi bisa berubah
        min_freshness=0.30,
        decay_factor=0.9981,
        description="Food preferences, hobbies, interests"
    ),
    MemoryCategory.RELATIONSHIP: CategoryTTL(
        half_life_days=730,
        min_freshness=0.20,
        decay_factor=0.9990,
        description="Marital status, family members, close relationships"
    ),
    MemoryCategory.SKILL: CategoryTTL(
        half_life_days=1095,    # skill jarang hilang
        min_freshness=0.40,
        decay_factor=0.9994,
        description="Technical skills, languages, certifications"
    ),
    MemoryCategory.BELIEF: CategoryTTL(
        half_life_days=365,
        min_freshness=0.25,
        decay_factor=0.9981,
        description="Opinions, values, political views"
    ),
    MemoryCategory.FACT: CategoryTTL(
        half_life_days=3650,    # fakta objektif sangat stabil
        min_freshness=0.50,
        decay_factor=0.9998,
        description="Objective facts unlikely to change"
    ),
    MemoryCategory.GENERAL: CategoryTTL(
        half_life_days=365,
        min_freshness=0.20,
        decay_factor=0.9981,
        description="Uncategorized memories"
    ),
}


class TTLConfig:
    """
    Konfigurasi TTL yang bisa di-customize per deployment.

    Usage:
        config = TTLConfig()
        config.set_half_life("employment", 90)  # override default

        mw = MemWatch(ttl_config=config)
    """

    def __init__(self, overrides: Optional[Dict[str, Dict[str, Any]]] = None):
        # Deep copy: setiap instance punya config sendiri. Tanpa ini,
        # set_half_life() pada satu instance ikut mengubah DEFAULT_TTL_CONFIG
        # dan semua TTLConfig lain di proses yang sama.
        self._config: Dict[str, CategoryTTL] = {
            str(k.value): copy.deepcopy(v) for k, v in DEFAULT_TTL_CONFIG.items()
        }
        if overrides:
            for cat, values in overrides.items():
                if cat not in self._config:
                    base = copy.deepcopy(self._config[MemoryCategory.GENERAL.value])
                    base.description = f"Custom category '{cat}'"
                    self._config[cat] = base
                ttl = self._config[cat]
                for attr, val in values.items():
                    if not hasattr(ttl, attr):
                        raise ValueError(f"Unknown TTL attribute '{attr}' for '{cat}'")
                    setattr(ttl, attr, val)
                # half_life tanpa decay_factor eksplisit → turunkan decay_factor
                if "half_life_days" in values and "decay_factor" not in values:
                    ttl.decay_factor = CategoryTTL.decay_for_half_life(ttl.half_life_days)

    def get(self, category: str) -> CategoryTTL:
        return self._config.get(category, self._config[MemoryCategory.GENERAL.value])

    def categories(self) -> list:
        return list(self._config)

    def set_half_life(self, category: str, days: float) -> None:
        """
        Set half-life untuk kategori. Kategori yang belum ada akan dibuat
        (mewarisi min_freshness dari 'general').
        """
        decay = CategoryTTL.decay_for_half_life(days)
        if category not in self._config:
            base = copy.deepcopy(self._config[MemoryCategory.GENERAL.value])
            base.description = f"Custom category '{category}'"
            self._config[category] = base
        self._config[category].half_life_days = days
        self._config[category].decay_factor = decay

    def to_dict(self) -> Dict:
        return {
            k: {
                "half_life_days": v.half_life_days,
                "min_freshness": v.min_freshness,
                "decay_factor": v.decay_factor,
                "description": v.description,
            }
            for k, v in self._config.items()
        }
