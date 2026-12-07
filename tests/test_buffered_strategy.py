from tidequant.strategy import select_sells_buys


def test_buffer_zero_behaves_like_plain_topk():
    """buffer=0：持仓一旦跌出 top-k 就卖出。"""
    ranked = [f"S{i}" for i in range(10)]
    held = ["S0", "S1", "S9"]  # S9 排名 10（跌出 top3）
    sell, buy = select_sells_buys(ranked, held, topk=3, buffer=0)
    assert sell == ["S9"]
    assert buy == ["S2"]


def test_buffer_keeps_stock_that_is_still_inside_band():
    """buffer>0：排名仍在 top(k+buffer) 内的持仓不卖。"""
    ranked = [f"S{i}" for i in range(10)]
    held = ["S0", "S5"]  # S5 排名 6，在 top(3+3)=6 内（含）
    sell, buy = select_sells_buys(ranked, held, topk=3, buffer=3)
    assert sell == []
    assert buy == []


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
