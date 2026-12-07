from tidequant.strategy import select_sells_buys


def test_buffer_zero_behaves_like_plain_topk():
    """buffer=0：持仓一旦跌出 top-k 就卖出。"""
    ranked = [f"S{i}" for i in range(10)]
    held = ["S0", "S1", "S9"]  # S9 排名 10（跌出 top3）
    sell, buy = select_sells_buys(ranked, held, topk=3, buffer=0)
    assert sell == ["S9"]
    assert buy == ["S2"]


def test_buffer_keeps_stock_that_is_still_inside_band():
    """buffer>0：排名仍在 top(k+buffer) 内的持仓不卖（但仍会补足到 topk 只）。"""
    ranked = [f"S{i}" for i in range(10)]
    held = ["S0", "S5"]  # S5 排名 6，在 top(3+3)=6 内（含）
    sell, buy = select_sells_buys(ranked, held, topk=3, buffer=3)
    assert sell == []
    assert len(buy) == 1  # 只补足持仓数，不换仓


def test_buffer_sells_only_beyond_band():
    ranked = [f"S{i}" for i in range(10)]
    held = ["S0", "S6", "S9"]  # band = top(3+3)=6 → S6(第7名) 与 S9 跌出
    sell, buy = select_sells_buys(ranked, held, topk=3, buffer=3)
    assert set(sell) == {"S6", "S9"}
    assert buy == ["S1", "S2"]


def test_more_buffer_means_fewer_sells():
    ranked = [f"S{i}" for i in range(50)]
    held = ["S0", "S10", "S20", "S30"]
    sells_small = select_sells_buys(ranked, held, topk=10, buffer=0)[0]
    sells_big = select_sells_buys(ranked, held, topk=10, buffer=20)[0]
    assert len(sells_big) < len(sells_small)


def test_never_buys_a_stock_we_hold():
    ranked = [f"S{i}" for i in range(10)]
    held = ["S0", "S9"]
    sell, buy = select_sells_buys(ranked, held, topk=1, buffer=0)
    assert not set(buy) & set(held)
    assert len(buy) == len(sell)


def test_empty_portfolio_buys_topk_to_open_position():
    """空仓时必须建仓到 topk —— 否则组合永远是空的。"""
    ranked = [f"S{i}" for i in range(10)]
    sell, buy = select_sells_buys(ranked, [], topk=3, buffer=0)
    assert sell == []
    assert buy == ["S0", "S1", "S2"]


def test_partial_portfolio_tops_up_to_topk():
    ranked = [f"S{i}" for i in range(10)]
    sell, buy = select_sells_buys(ranked, ["S0"], topk=3, buffer=0)
    assert len(buy) == 2  # 补足到 3 只


def test_n_drop_caps_daily_sells():
    """每日卖出数必须有上限：否则触发缓冲带就全卖，换手失控。"""
    ranked = [f"S{i}" for i in range(50)]
    held = ["S30", "S35", "S40", "S45", "S49"]  # 全部跌出 top(3+3)=6
    sell_all, _ = select_sells_buys(ranked, held, topk=3, buffer=3)
    sell_capped, _ = select_sells_buys(ranked, held, topk=3, buffer=3, n_drop=2)
    assert len(sell_all) == 5
    assert len(sell_capped) == 2
    # 先卖排名最差的
    assert sell_capped == ["S49", "S45"]
