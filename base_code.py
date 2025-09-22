# -*- coding: utf-8 -*-
"""
Created on Sun Aug  1 22:29:05 2021

@author: guna3
"""
# %%
import requests
import json
from pprint import pprint
import pandas as pd
from numba import (
    jit,
    NumbaDeprecationWarning,
    NumbaPendingDeprecationWarning,
    NumbaWarning,
)
import warnings
import numpy as np
from itertools import combinations
import time
from tqdm import tqdm

# %%


def get_player_history(
    player_id, history="gameweek", base_url="https://fantasy.premierleague.com/api/"
):
    """get all gameweek info for a given player_id"""
    # send GET request to
    # https://fantasy.premierleague.com/api/element-summary/{PID}/

    history_types = ["gameweek", "season", "fixtures"]
    if history in history_types:
        r = requests.get(base_url + "element-summary/" + str(player_id) + "/").json()

        if history == "gameweek":
            df = pd.json_normalize(r["history"])

        elif history == "season":
            df = pd.json_normalize(r["history_past"])

        elif history == "fixtures":
            df = pd.json_normalize(r["fixtures"])

    else:
        raise ValueError("Invalid input choose one of gameweek, season, fixture")

    return df

get_player_history(1, "fixtures")
# %%

base_url = "https://fantasy.premierleague.com/api/"
request = requests.get(base_url + "bootstrap-static/").json()
pprint(request, indent=2, depth=1, compact=True)

players = request["elements"]
pprint(players[0])

players = pd.json_normalize(players)
players = players.reset_index()
players.rename({"index": "Player_ID"}, axis=1, inplace=True)
teams = pd.json_normalize(request["teams"])
positions = pd.json_normalize(request["element_types"])

df = pd.merge(left=players, right=teams, left_on="team", right_on="id")

df = df.merge(positions, left_on="element_type", right_on="id")

df = df.rename(columns={"name": "team_name", "singular_name": "position_name"})

required_data = df[
    [
        "Player_ID",
        "first_name",
        "second_name",
        "position_name",
        "team_name",
        "now_cost",
        "points_per_game",
        "total_points",
        "selected_by_percent",
        "status",
        "clean_sheets",
        "goals_scored",
        "assists",
        "goals_conceded",
        "own_goals",
        "minutes",
        "penalties_saved",
        "penalties_missed",
        "yellow_cards",
        "red_cards",
        "saves",
        "bonus",
        "ict_index",
        "strength",
        "influence",
        "creativity",
        "threat",
    ]
]

required_data = required_data.rename(
    columns={
        "position_name": "position",
        "now_cost": "cost",
        "team_name": "team",
        "minutes": "minutes_played",
    }
)

required_data["cost"] = (required_data["cost"] / 10).astype("float64")
required_data["points_per_game"] = (required_data["points_per_game"]).astype("float64")
required_data["selected_by_percent"] = (required_data["selected_by_percent"]).astype(
    "float64"
) / 100
required_data["ict_index"] = (required_data["ict_index"]).astype("float64")
required_data["influence"] = (required_data["influence"]).astype("float64")
required_data["creativity"] = (required_data["creativity"]).astype("float64")
required_data["threat"] = (required_data["threat"]).astype("float64")

numeric_cols = required_data.select_dtypes(exclude="object")
corr = numeric_cols.corr()

goalkeepers = required_data[required_data["position"] == "Goalkeeper"].reset_index(
    drop=True
)
defenders = required_data[required_data["position"] == "Defender"].reset_index(
    drop=True
)
midfielders = required_data[required_data["position"] == "Midfielder"].reset_index(
    drop=True
)
forwards = required_data[required_data["position"] == "Forward"].reset_index(drop=True)
del players
del positions
del request
del teams
del required_data
# %%
goalkeepers_corr = (
    goalkeepers.select_dtypes(exclude="object").drop(["Player_ID"], axis=1).corr()
)
defenders_corr = (
    defenders.select_dtypes(exclude="object").drop(["Player_ID"], axis=1).corr()
)
midfielders_corr = (
    midfielders.select_dtypes(exclude="object").drop(["Player_ID"], axis=1).corr()
)
forwards_corr = (
    forwards.select_dtypes(exclude="object").drop(["Player_ID"], axis=1).corr()
)

for corr in [goalkeepers_corr, defenders_corr, midfielders_corr, forwards_corr]:
    corr.fillna(0, inplace=True)
    corr.sort_values(by=["total_points"], axis=0, ascending=False, inplace=True)

# %%
# Defenders

def_weighting = defenders_corr.sort_values(
    by=["total_points"], axis=0, ascending=False
).drop("total_points")

weights_d = (
    def_weighting["total_points"]
    .apply(lambda x: x / (def_weighting["total_points"].sum()))
    .to_dict()
)
numeric_cols = defenders.select_dtypes(exclude="object").columns
def_rank = defenders.copy()

for col in numeric_cols:
    if col != "Player_ID":
        def_rank[col] = def_rank[col].rank(method="min")
    else:
        pass

def_rank["total_score"] = 0

for col in numeric_cols:
    try:
        def_rank[col] * weights_d[col]
    except:
        continue
    else:
        if col not in [
            "cost",
            "own_goals",
            "penalties_missed",
            "yellow_cards",
            "goals_conceded",
        ]:
            def_rank["total_score"] = def_rank["total_score"] + (
                def_rank[col] * weights_d[col]
            )

        else:
            def_rank["total_score"] = def_rank["total_score"] - (
                def_rank[col] * weights_d[col]
            )


#%%
# Midfielders
mid_weighting = midfielders_corr.sort_values(
    by=["total_points"], axis=0, ascending=False
).drop(["total_points", "saves", "penalties_saved", "goals_conceded"])

weights_m = (
    mid_weighting["total_points"]
    .apply(lambda x: x / (mid_weighting["total_points"].sum()))
    .to_dict()
)
numeric_cols = midfielders.select_dtypes(exclude="object").columns
mid_rank = midfielders.copy()

for col in numeric_cols:
    if col != "Player_ID":
        mid_rank[col] = mid_rank[col].rank(method="min")
    else:
        pass

mid_rank["total_score"] = 0

for col in numeric_cols:
    try:
        mid_rank[col] * weights_m[col]
    except:
        continue
    else:
        if col not in [
            "cost",
            "own_goals",
            "penalties_missed",
            "yellow_cards",
            "goals_conceded",
            "red_cards",
        ]:
            mid_rank["total_score"] = mid_rank["total_score"] + (
                mid_rank[col] * weights_m[col]
            )

        else:
            mid_rank["total_score"] = mid_rank["total_score"] - (
                mid_rank[col] * weights_m[col]
            )

#%%
# Forwards

fwd_weighting = forwards_corr.sort_values(
    by=["total_points"], axis=0, ascending=False
).drop(["total_points", "goals_conceded", "saves", "penalties_saved"])

weights_f = (
    fwd_weighting["total_points"]
    .apply(lambda x: x / (fwd_weighting["total_points"].sum()))
    .to_dict()
)
numeric_cols = forwards.select_dtypes(exclude="object").columns
fwd_rank = forwards.copy()

for col in numeric_cols:
    if col != "Player_ID":
        fwd_rank[col] = fwd_rank[col].rank(method="min")
    else:
        pass

fwd_rank["total_score"] = 0

for col in numeric_cols:
    try:
        fwd_rank[col] * weights_f[col]
    except:
        continue
    else:
        if col not in [
            "cost",
            "own_goals",
            "penalties_missed",
            "yellow_cards",
            "red_cards",
        ]:
            fwd_rank["total_score"] = fwd_rank["total_score"] + (
                fwd_rank[col] * weights_f[col]
            )

        else:
            fwd_rank["total_score"] = fwd_rank["total_score"] - (
                fwd_rank[col] * weights_f[col]
            )


#%%
# Goalkeepers

gk_weighting = goalkeepers_corr.sort_values(
    by=["total_points"], axis=0, ascending=False
).drop(["total_points"])

weights_gk = (
    gk_weighting["total_points"]
    .apply(lambda x: x / (gk_weighting["total_points"].sum()))
    .to_dict()
)
numeric_cols = goalkeepers.select_dtypes(exclude="object").columns
gk_rank = goalkeepers.copy()

for col in numeric_cols:
    if col != "Player_ID":
        gk_rank[col] = gk_rank[col].rank(method="min")
    else:
        pass

gk_rank["total_score"] = 0

for col in numeric_cols:
    try:
        gk_rank[col] * weights_gk[col]
    except:
        continue
    else:
        if col not in [
            "cost",
            "own_goals",
            "penalties_missed",
            "yellow_cards",
            "red_cards",
        ]:
            gk_rank["total_score"] = gk_rank["total_score"] + (
                gk_rank[col] * weights_gk[col]
            )

        else:
            gk_rank["total_score"] = gk_rank["total_score"] - (
                gk_rank[col] * weights_gk[col]
            )

cmob = ("Leno", "Pope")
gk_rank[(gk_rank.second_name.isin(cmob))]["total_score"].sum()
#%%
gk1 = (
    goalkeepers.merge(gk_rank, on="Player_ID", suffixes=("", "_DROP"))
    .filter(regex="^(?!.*_DROP)")
    .reset_index(drop=True)
)
def1 = (
    defenders.merge(def_rank, on="Player_ID", suffixes=("", "_DROP"))
    .filter(regex="^(?!.*_DROP)")
    .reset_index(drop=True)
)
mid1 = (
    midfielders.merge(mid_rank, on="Player_ID", suffixes=("", "_DROP"))
    .filter(regex="^(?!.*_DROP)")
    .reset_index(drop=True)
)
fwd1 = (
    forwards.merge(fwd_rank, on="Player_ID", suffixes=("", "_DROP"))
    .filter(regex="^(?!.*_DROP)")
    .reset_index(drop=True)
)
#%%
# Allocation Model


def player_allocation(
    position="",
    investment=float(0),
    player_info=pd.DataFrame(),
    start11=False,
    nplayers=0,
    frame_length=60,
):

    player_info_1 = player_info[["Player_ID", "cost", "total_score", "team"]]
    player_info_1 = player_info_1.sort_values(by="total_score", ascending=False).head(
        frame_length
    )

    if position not in ["gk", "def", "mid", "fwd"]:
        raise ValueError("Position must be one of gk, def, mid, fwd")

    else:
        if position in ["def", "mid"]:
            if start11 == False:
                max_players = 5
            else:
                max_players = nplayers

        elif position == "fwd":
            if start11 == False:
                max_players = 3
            else:
                max_players = nplayers

        elif position == "gk":
            if start11 == False:
                max_players = 2
            else:
                max_players = nplayers

    ids = np.array(player_info_1["Player_ID"])
    possible_combinations = list(combinations(ids, max_players))
    score_keeper = np.array([0, 0])

    length = len(list(possible_combinations))
    numbers = np.array(range(length))
    for n in tqdm(numbers, desc="Completion", ascii="123456789#"):
        combi = possible_combinations[n]
        players = player_info_1[player_info_1["Player_ID"].isin(list(combi))]
        cost = sum(np.array(players["cost"]))

        if cost > investment:
            pass
        else:
            if n == 0:
                score_keeper[0] = sum(np.array(players["total_score"]))
                score_keeper[1] = sum(np.array(players["total_score"]))
                final_combination = players
            else:
                score_keeper[0] = sum(np.array(players["total_score"]))
                if score_keeper[0] > score_keeper[1]:
                    final_combination = players
                    score_keeper[1] = score_keeper[0]
                else:
                    pass

    final = (
        player_info.merge(final_combination, on="Player_ID", suffixes=("", "_DROP"))
        .filter(regex="^(?!.*_DROP)")
        .reset_index(drop=True)
    )

    total_cost = sum(final["cost"])
    print(f"\nTotal cost of players is {total_cost}")
    return final


#%%
start = time.time()
selected_gk = player_allocation(position="gk", investment=10, player_info=gk1)
end = time.time()
print((end - start) / 60)

#%%
start = time.time()
selected_gk = player_allocation(position="gk", investment=10, player_info=gk1)
selected_def = player_allocation(position="def", investment=25, player_info=def1)
selected_mid = player_allocation(position="mid", investment=37, player_info=mid1)
selected_fwd = player_allocation(position="fwd", investment=28, player_info=fwd1)
end = time.time()
print((end - start) / 60)

#%%
team = pd.concat([selected_gk, selected_def, selected_mid, selected_fwd])

#%%
# Starting 11

def11 = player_allocation(
    position="def",
    investment=20.5,
    player_info=def1,
    start11=True,
    nplayers=3,
    frame_length=100,
)


mid11 = player_allocation(
    position="mid",
    investment=30,
    player_info=mid1,
    start11=True,
    nplayers=4,
    frame_length=100,
)

fwd11 = player_allocation(
    position="fwd",
    investment=28,
    player_info=fwd1,
    start11=True,
    nplayers=3,
    frame_length=100,
)

gk11 = player_allocation(
    position="gk",
    investment=6,
    player_info=gk1,
    start11=True,
    nplayers=1,
    frame_length=100,
)

def_subs = player_allocation(
    position="def",
    investment=10,
    player_info=def1,
    start11=True,
    nplayers=2,
    frame_length=100,
)

mid_subs = player_allocation(
    position="mid",
    investment=4.5,
    player_info=mid1,
    start11=True,
    nplayers=1,
    frame_length=100,
)

gk_subs = player_allocation(
    position="gk",
    investment=4,
    player_info=gk1,
    start11=True,
    nplayers=1,
    frame_length=100,
)
final_team = pd.concat([gk11, gk_subs, def11, def_subs, mid11, mid_subs, fwd11])

sum(def11["cost"])

player_allocation(
    position="def",
    investment=4,
    player_info=def1,
    start11=True,
    nplayers=2,
    frame_length=100,
)

a = def1[def1["cost"] <= 4.5].sort_values(by="total_score", ascending=False)

