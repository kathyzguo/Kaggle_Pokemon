"""Build per-pokemon and per-pair side features from the PokeAPI CSV dump (external data).

Usage:
  mkdir -p external && cd external && for f in pokemon pokemon_stats pokemon_types type_efficacy pokemon_species; do
    curl -sfLO https://raw.githubusercontent.com/PokeAPI/pokeapi/master/data/v2/csv/$f.csv; done
  .venv/bin/python prep_pokedex.py

Output: artifacts/pokedex.npz   (index i = pokedex number i + 1)
  stats      float32 [1025, 6]     hp, attack, defense, sp.attack, sp.defense, speed
  types      int8    [1025, 2]     0-based type ids; slot 2 is -1 for single-type pokemon
  extra      float32 [1025, 8]     height, weight, base_experience, generation, legendary, mythical,
                                   capture_rate, is_baby
  type_eff   float32 [1025, 1025, 2]  damage multiplier of a's slot-1 / slot-2 type against b
                                      (slot 2 repeats slot 1 for single-type attackers)
"""
import numpy as np
import pandas as pd

from pokewar import NUM_POKEMON

EXT, OUT, N_TYPES = "external", "artifacts/pokedex.npz", 18


def main():
    ids = np.arange(1, NUM_POKEMON + 1)
    stats = (pd.read_csv(f"{EXT}/pokemon_stats.csv").pivot(index="pokemon_id", columns="stat_id", values="base_stat")
             .loc[ids, [1, 2, 3, 4, 5, 6]].to_numpy(np.float32))

    t = pd.read_csv(f"{EXT}/pokemon_types.csv").pivot(index="pokemon_id", columns="slot", values="type_id").loc[ids]
    types = t.fillna(0).to_numpy(np.int64) - 1          # -1 marks a missing second type
    if types[:, 0].min() < 0 or types.max() >= N_TYPES:
        raise ValueError("unexpected type ids")

    chart = np.ones((N_TYPES, N_TYPES), np.float32)      # chart[attacking type, defending type]
    eff = pd.read_csv(f"{EXT}/type_efficacy.csv")
    eff = eff[(eff.damage_type_id <= N_TYPES) & (eff.target_type_id <= N_TYPES)]
    chart[eff.damage_type_id - 1, eff.target_type_id - 1] = eff.damage_factor / 100

    def vs(att_type):
        """[1025(attacker), 1025(defender)] multiplier of each attacker's type against each defender."""
        m = chart[att_type][:, types[:, 0]]
        second = types[:, 1] >= 0
        m[:, second] *= chart[att_type][:, types[second, 1]]
        return m

    slot1 = vs(types[:, 0])
    slot2 = np.where((types[:, 1] >= 0)[:, None], vs(np.maximum(types[:, 1], 0)), slot1)

    p = pd.read_csv(f"{EXT}/pokemon.csv").set_index("id").loc[ids]
    s = pd.read_csv(f"{EXT}/pokemon_species.csv").set_index("id").loc[p.species_id]
    extra = np.stack([p.height, p.weight, p.base_experience, s.generation_id, s.is_legendary, s.is_mythical,
                      s.capture_rate, s.is_baby], 1).astype(np.float32)
    if np.isnan(stats).any() or np.isnan(extra).any():
        raise ValueError("missing pokedex values")

    np.savez_compressed(OUT, stats=stats, types=types.astype(np.int8), extra=extra,
                        type_eff=np.stack([slot1, slot2], -1).astype(np.float32))
    print(f"wrote {OUT}: stats {stats.shape}, types {types.shape}, extra {extra.shape}")
    for i in (0, 5, 24, 25, 149):
        print(f"  #{i + 1} {p.identifier.iloc[i]:12s} stats {stats[i].astype(int).tolist()} types {types[i].tolist()}")
    print("  charizard(6) attacking bulbasaur(1):", slot1[5, 0], slot2[5, 0], "| pikachu(25) attacking charizard(6):", slot1[24, 5])


if __name__ == "__main__":
    main()
