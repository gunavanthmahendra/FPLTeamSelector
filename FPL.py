import requests
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from itertools import combinations
from tqdm import tqdm

# Defining the player allocation class


class player_allocation:
    def __init__(self, base_url):
        self.url = base_url

    def get_individual_player_data(self, player_id, history="gameweek"):
        # get all gameweek info for a given player_id
        # send GET request to
        # https://fantasy.premierleague.com/api/element-summary/{PID}/

        history_types = ["gameweek", "season", "fixtures"]
        if history in history_types:
            r = requests.get(
                self.url + "element-summary/" + str(player_id) + "/"
            ).json()

            if history == "gameweek":
                df = pd.json_normalize(r["history"])

            elif history == "season":
                df = pd.json_normalize(r["history_past"])

            elif history == "fixtures":
                df = pd.json_normalize(r["fixtures"])

        else:
            raise ValueError("Invalid input choose one of gameweek, season, fixture")

        return df

    def get_player_data(self, fixtures=False, nfixture=5):
        # Function to get player data from the API
        # Fixture parameters, returns the next n number of fixtures for the player

        request = requests.get(self.url + "bootstrap-static/").json()
        players = request["elements"]
        players = pd.json_normalize(players)
        teams = pd.json_normalize(request["teams"])
        positions = pd.json_normalize(request["element_types"])

        df = pd.merge(
            left=players,
            right=teams,
            left_on="team",
            right_on="id",
            suffixes=("", "_DROP"),
        ).filter(regex="^(?!.*_DROP)")

        df = df.merge(
            positions, left_on="element_type", right_on="id", suffixes=("", "_DROP")
        ).filter(regex="^(?!.*_DROP)")

        df = df.rename(
            columns={
                "name": "team_name",
                "singular_name": "position_name",
                "id": "Player_ID",
            }
        )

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
        ].reset_index(drop=True)

        if fixtures:
            required_data["fixture_difficulty"] = 0
            for index, player_id in tqdm(
                list(zip(required_data.index, required_data["Player_ID"])),
                desc="Curating Fixtures",
                ascii="123456789#",
            ):
                fixtures_data = self.get_individual_player_data(
                    player_id, history="fixtures"
                )
                fixtures_data = fixtures_data[fixtures_data["finished"] == False]

                required_data["fixture_difficulty"][index] = sum(
                    list(fixtures_data["difficulty"].head(nfixture))
                )
                required_data["fixture_difficulty"] = (
                    required_data["fixture_difficulty"]
                ).astype("float64")
            required_data["fixture_difficulty"] = (required_data["threat"]).astype(
                "category"
            )

        required_data = required_data.rename(
            columns={
                "position_name": "position",
                "now_cost": "cost",
                "team_name": "team",
                "minutes": "minutes_played",
            }
        )

        required_data["cost"] = (required_data["cost"] / 10).astype("float64")
        required_data["points_per_game"] = (required_data["points_per_game"]).astype(
            "float64"
        )
        required_data["selected_by_percent"] = (
            required_data["selected_by_percent"]
        ).astype("float64") / 100
        required_data["ict_index"] = (required_data["ict_index"]).astype("float64")
        required_data["influence"] = (required_data["influence"]).astype("float64")
        required_data["creativity"] = (required_data["creativity"]).astype("float64")
        required_data["threat"] = (required_data["threat"]).astype("float64")

        numeric_cols = required_data.select_dtypes(exclude="object")
        corr = numeric_cols.corr()

        goalkeepers = required_data[
            required_data["position"] == "Goalkeeper"
        ].reset_index(drop=True)

        defenders = required_data[required_data["position"] == "Defender"].reset_index(
            drop=True
        )
        midfielders = required_data[
            required_data["position"] == "Midfielder"
        ].reset_index(drop=True)

        forwards = required_data[required_data["position"] == "Forward"].reset_index(
            drop=True
        )

        del players, positions, request, teams, required_data

        return goalkeepers, defenders, midfielders, forwards

    def prepare_data_for_allocation(
        self, position_data=pd.DataFrame(), position="", fixture=False
    ):
        lower = np.percentile(position_data["total_points"], 10)
        medium = np.percentile(position_data["total_points"], 25)
        med_high = np.percentile(position_data["total_points"], 50)
        high = np.percentile(position_data["total_points"], 75)
        higher = np.percentile(position_data["total_points"], 90)
        last = np.percentile(position_data["total_points"], 100)

        position_data = position_data.loc[position_data["total_points"] >= lower, :]
        buckets1 = [lower, medium, med_high, high, higher, last]
        labels1 = ["Low", "Med", "Med_high", "High", "Highest"]
        position_data["Bucket"] = pd.cut(
            position_data["total_points"], buckets1, labels=labels1
        )

        if position not in ["gk", "def", "mid", "fwd"]:
            raise ValueError("Position must be one of gk, def, mid, fwd")

        position_corr = (
            position_data.select_dtypes(exclude="object")
            .drop(["Player_ID"], axis=1)
            .corr()
            .sort_values(by=["total_points"], axis=0, ascending=False)
        )

        position_corr.fillna(0, inplace=True)

        if position == "def":
            weighting_df = position_corr.sort_values(
                by=["total_points"], axis=0, ascending=False
            ).drop("total_points")
            bad_atts = [
                "cost",
                "own_goals",
                "penalties_missed",
                "yellow_cards",
                "goals_conceded",
            ]

        elif position == "mid":
            weighting_df = position_corr.sort_values(
                by=["total_points"], axis=0, ascending=False
            ).drop(["total_points", "saves", "penalties_saved", "goals_conceded"])
            bad_atts = [
                "cost",
                "own_goals",
                "penalties_missed",
                "yellow_cards",
                "goals_conceded",
                "red_cards",
            ]

        elif position == "fwd":
            weighting_df = position_corr.sort_values(
                by=["total_points"], axis=0, ascending=False
            ).drop(["total_points", "goals_conceded", "saves", "penalties_saved"])
            bad_atts = [
                "cost",
                "own_goals",
                "penalties_missed",
                "yellow_cards",
                "red_cards",
            ]

        elif position == "gk":
            weighting_df = position_corr.sort_values(
                by=["total_points"], axis=0, ascending=False
            ).drop("total_points")
            bad_atts = [
                "cost",
                "own_goals",
                "penalties_missed",
                "yellow_cards",
                "red_cards",
            ]

        attribute_weights = (
            weighting_df["total_points"]
            .apply(lambda x: x / (weighting_df["total_points"].sum()))
            .to_dict()
        )

        if fixture:
            bad_atts.append("fixture_difficulty")
            position_rank = position_data.copy()

        else:
            position_rank = position_data.copy()
            try:
                position_rank = position_data.drop(["fixture_difficulty"], axis=1)
            except:
                pass

        numeric_cols = position_rank.select_dtypes(exclude="object").columns

        for col in numeric_cols:
            if col != "Player_ID":
                position_rank[col] = position_rank[col].rank(method="min")
            else:
                pass

        position_rank["total_score"] = 0

        for col in numeric_cols:
            try:
                position_rank[col] * attribute_weights[col]
            except:
                continue
            else:
                if col not in bad_atts:
                    position_rank["total_score"] = position_rank["total_score"] + (
                        position_rank[col] * attribute_weights[col]
                    )
                elif col == "fixture_difficulty":
                    print("fixture")
                    position_rank["total_score"] = position_rank["total_score"] - (
                        0.5 * position_rank["fixture_difficulty"]
                    )
                else:
                    position_rank["total_score"] = position_rank["total_score"] - (
                        position_rank[col] * attribute_weights[col]
                    )

        output_df = (
            position_data.merge(position_rank, on="Player_ID", suffixes=("", "_DROP"))
            .filter(regex="^(?!.*_DROP)")
            .reset_index(drop=True)
        )

        return output_df

    def player_allocation(
        self,
        position="",
        investment=float(0),
        player_info=pd.DataFrame(),
        start11=False,
        nplayers=0,
        frame_length=60,
    ):

        player_info_1 = player_info[["Player_ID", "cost", "total_score", "team"]]
        player_info_1 = player_info_1.sort_values(
            by="total_score", ascending=False
        ).head(frame_length)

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
        print(f"\nTotal cost of {position} is {total_cost}")
        return final

    def return_final_team(self, list_of_players=[]):
        return pd.concat(list_of_players)

