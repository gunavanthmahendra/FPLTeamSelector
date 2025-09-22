from FPL import player_allocation

player_allocator = player_allocation(base_url="https://fantasy.premierleague.com/api/")

gk_data, def_data, mid_data, fwd_data = player_allocator.get_player_data(fixtures=True)

gk1 = player_allocator.prepare_data_for_allocation(position_data=gk_data, position="gk")
def1 = player_allocator.prepare_data_for_allocation(
    position_data=def_data, position="def"
)
mid1 = player_allocator.prepare_data_for_allocation(
    position_data=mid_data, position="mid"
)
fwd1 = player_allocator.prepare_data_for_allocation(
    position_data=fwd_data, position="fwd"
)

# Starting 11
goalkeepers = player_allocator.player_allocation(
    position="gk",
    investment=6,
    player_info=gk1,
    start11=True,
    nplayers=1,
    frame_length=100,
)

defenders = player_allocator.player_allocation(
    position="def",
    investment=20.5,
    player_info=def1,
    start11=True,
    nplayers=3,
    frame_length=100,
)

midfielders = player_allocator.player_allocation(
    position="mid",
    investment=30,
    player_info=mid1,
    start11=True,
    nplayers=4,
    frame_length=100,
)

forwards = player_allocator.player_allocation(
    position="fwd",
    investment=28,
    player_info=fwd1,
    start11=True,
    nplayers=3,
    frame_length=100,
)

def_subs = player_allocator.player_allocation(
    position="def",
    investment=10,
    player_info=def1,
    start11=True,
    nplayers=2,
    frame_length=100,
)

mid_subs = player_allocator.player_allocation(
    position="mid",
    investment=4.5,
    player_info=mid1,
    start11=True,
    nplayers=1,
    frame_length=100,
)

gk_subs = player_allocator.player_allocation(
    position="gk",
    investment=4,
    player_info=gk1,
    start11=True,
    nplayers=1,
    frame_length=100,
)

final = player_allocator.return_final_team(
    list_of_players=[
        goalkeepers,
        gk_subs,
        defenders,
        def_subs,
        midfielders,
        mid_subs,
        forwards,
    ]
).reset_index()
