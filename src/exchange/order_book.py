"""HOSE-Compliant Limit Order Book (Price-Time Priority) & Honest Inventory Ledger.

Implements Vietnam HOSE microstructure rules (Circular 203 / HOSE Equity Spec):
- Price ticks (VND): `< 10,000 -> 10 VND`, `10,000..49,950 -> 50 VND`, `>= 50,000 -> 100 VND`.
- Daily ±7% reference price band (`floor`, `ceiling`) rounded conservatively inside the band.
- Board-lot quantity rounding to multiples of `100` shares.
- FIFO Price-Time Priority matching (`BUY` high->low bids, `SELL` low->high asks).
- Honest `InventoryLedger` tracking FIFO T+2.5 lots, realized PnL, unrealized PnL, and fees.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Deque, Dict, List, Literal, Optional, Tuple

Side = Literal["BUY", "SELL"]


def hose_tick_size(price_vnd: float) -> float:
    """Return official HOSE equity tick size in VND."""
    px = float(price_vnd)
    if px < 10_000.0:
        return 10.0
    if px < 50_000.0:
        return 50.0
    return 100.0


def round_to_hose_tick(price_vnd: float, side: str = "nearest") -> float:
    """Round a VND price to the valid HOSE tick grid (`nearest`, `down`, or `up`)."""
    px = max(10.0, float(price_vnd))
    tick = hose_tick_size(px)
    # Handle boundary transitions gracefully (e.g. 9,995 -> 10,000 where tick switches 10 -> 50)
    if side == "down":
        val = math.floor((px + 1e-9) / tick) * tick
    elif side == "up":
        val = math.ceil((px - 1e-9) / tick) * tick
    else:
        val = round(px / tick) * tick
    return float(max(10.0, round(val, 2)))


def hose_price_limits(ref_price_vnd: float, limit_pct: float = 0.07) -> Tuple[float, float]:
    """Return official HOSE `(floor_vnd, ceiling_vnd)` rounded strictly within ±limit_pct."""
    ref = float(ref_price_vnd)
    raw_floor = ref * (1.0 - limit_pct)
    raw_ceil = ref * (1.0 + limit_pct)
    floor_px = round_to_hose_tick(raw_floor, side="up")
    ceil_px = round_to_hose_tick(raw_ceil, side="down")
    if floor_px > ceil_px:
        mid = round_to_hose_tick(ref, side="nearest")
        return mid, mid
    return floor_px, ceil_px


def round_to_hose_lot(shares: float, lot_size: int = 100) -> int:
    """Round share quantity down to the nearest HOSE board lot (multiples of 100)."""
    if shares <= 0 or lot_size <= 0:
        return 0
    return int(shares // lot_size) * int(lot_size)


@dataclass
class Order:
    """Resting or incoming limit order on the book."""

    order_id: int
    side: Side
    price_vnd: float
    qty: int
    remaining_qty: int
    timestamp: int
    owner: str = "MARKET"


@dataclass
class Fill:
    """Executed trade fill produced by matching an incoming order against a resting order."""

    maker_order_id: int
    taker_owner: str
    maker_owner: str
    side: Side
    price_vnd: float
    qty: int
    timestamp: int

    @property
    def notional_vnd(self) -> float:
        return float(self.price_vnd) * float(self.qty)


@dataclass
class OrderBookSnapshot:
    """Point-in-time Limit Order Book depth & microstructure feature summary."""

    ticker: str
    best_bid: Optional[float]
    best_ask: Optional[float]
    mid_price: Optional[float]
    spread_vnd: Optional[float]
    spread_bps: Optional[float]
    bid_depth_l1: int
    ask_depth_l1: int
    bid_depth_top_k: int
    ask_depth_top_k: int
    order_book_imbalance: float
    bid_levels: List[Tuple[float, int]]
    ask_levels: List[Tuple[float, int]]


class LimitOrderBook:
    """In-memory Price-Time Priority Limit Order Book for a single HOSE equity."""

    def __init__(self, ticker: str = "BANK"):
        self.ticker = ticker
        self._next_order_id = 1
        self._bids: Dict[float, Deque[Order]] = {}
        self._asks: Dict[float, Deque[Order]] = {}
        self._order_index: Dict[int, Order] = {}
        self.last_trade_price: Optional[float] = None
        self.trade_history: List[Fill] = []

    def clear(self) -> None:
        """Remove all resting orders (e.g. between daily opening auctions)."""
        self._bids.clear()
        self._asks.clear()
        self._order_index.clear()

    def _sorted_bid_prices(self) -> List[float]:
        return sorted(self._bids.keys(), reverse=True)

    def _sorted_ask_prices(self) -> List[float]:
        return sorted(self._asks.keys())

    @staticmethod
    def _clean_empty_level(book_side: Dict[float, Deque[Order]], price: float) -> None:
        q = book_side.get(price)
        if q is not None and not q:
            del book_side[price]

    def best_bid(self) -> Optional[float]:
        return max(self._bids.keys()) if self._bids else None

    def best_ask(self) -> Optional[float]:
        return min(self._asks.keys()) if self._asks else None

    def _match_against_side(
        self,
        taker_side: Side,
        qty: int,
        timestamp: int,
        owner: str,
        limit_price: Optional[float] = None,
    ) -> Tuple[List[Fill], int]:
        fills: List[Fill] = []
        rem = int(qty)
        if rem <= 0:
            return fills, 0

        opp_side = self._asks if taker_side == "BUY" else self._bids

        while rem > 0 and opp_side:
            best_opp_px = min(opp_side.keys()) if taker_side == "BUY" else max(opp_side.keys())
            if limit_price is not None:
                if taker_side == "BUY" and best_opp_px > limit_price + 1e-9:
                    break
                if taker_side == "SELL" and best_opp_px < limit_price - 1e-9:
                    break

            q = opp_side[best_opp_px]
            while rem > 0 and q:
                maker = q[0]
                fill_qty = min(rem, maker.remaining_qty)
                if fill_qty > 0:
                    fill = Fill(
                        maker_order_id=maker.order_id,
                        taker_owner=owner,
                        maker_owner=maker.owner,
                        side=taker_side,
                        price_vnd=best_opp_px,
                        qty=fill_qty,
                        timestamp=timestamp,
                    )
                    fills.append(fill)
                    self.trade_history.append(fill)
                    self.last_trade_price = best_opp_px
                    rem -= fill_qty
                    maker.remaining_qty -= fill_qty

                if maker.remaining_qty <= 0:
                    q.popleft()
                    self._order_index.pop(maker.order_id, None)

            self._clean_empty_level(opp_side, best_opp_px)

        return fills, rem

    def submit_limit_order(
        self,
        side: Side,
        price_vnd: float,
        qty: int,
        timestamp: int = 0,
        owner: str = "MARKET",
        round_tick: bool = True,
    ) -> Tuple[Order, List[Fill]]:
        """Submit a limit order; crosses opposite side first, rests remainder on book."""
        px = round_to_hose_tick(price_vnd, side="nearest") if round_tick else float(price_vnd)
        q_int = max(0, int(qty))
        order_id = self._next_order_id
        self._next_order_id += 1

        fills, rem = self._match_against_side(
            taker_side=side,
            qty=q_int,
            timestamp=timestamp,
            owner=owner,
            limit_price=px,
        )

        order = Order(
            order_id=order_id,
            side=side,
            price_vnd=px,
            qty=q_int,
            remaining_qty=rem,
            timestamp=timestamp,
            owner=owner,
        )
        if rem > 0:
            own_side = self._bids if side == "BUY" else self._asks
            if px not in own_side:
                own_side[px] = deque()
            own_side[px].append(order)
            self._order_index[order_id] = order
        return order, fills

    def submit_market_order(
        self,
        side: Side,
        qty: int,
        timestamp: int = 0,
        owner: str = "BOT",
        max_slippage_pct: Optional[float] = None,
    ) -> List[Fill]:
        """Execute a market order walking the opposite book (with optional slippage cap)."""
        limit_px: Optional[float] = None
        if max_slippage_pct is not None and max_slippage_pct >= 0:
            ref = self.best_ask() if side == "BUY" else self.best_bid()
            if ref is not None:
                limit_px = ref * (1.0 + max_slippage_pct) if side == "BUY" else ref * (1.0 - max_slippage_pct)

        fills, _ = self._match_against_side(
            taker_side=side,
            qty=max(0, int(qty)),
            timestamp=timestamp,
            owner=owner,
            limit_price=limit_px,
        )
        return fills

    def cancel_order(self, order_id: int) -> bool:
        """Cancel a resting order by ID. Returns True if found and removed."""
        order = self._order_index.pop(order_id, None)
        if order is None:
            return False
        book_side = self._bids if order.side == "BUY" else self._asks
        q = book_side.get(order.price_vnd)
        if q is not None:
            try:
                q.remove(order)
            except ValueError:
                pass
            self._clean_empty_level(book_side, order.price_vnd)
        order.remaining_qty = 0
        return True

    def snapshot(self, levels: int = 5) -> OrderBookSnapshot:
        """Return top-K depth levels and order-book microstructure features."""
        bid_prices = self._sorted_bid_prices()[:levels]
        ask_prices = self._sorted_ask_prices()[:levels]

        bid_lvls = [(p, int(sum(o.remaining_qty for o in self._bids[p]))) for p in bid_prices]
        ask_lvls = [(p, int(sum(o.remaining_qty for o in self._asks[p]))) for p in ask_prices]

        bb = bid_lvls[0][0] if bid_lvls else None
        ba = ask_lvls[0][0] if ask_lvls else None
        b_l1 = bid_lvls[0][1] if bid_lvls else 0
        a_l1 = ask_lvls[0][1] if ask_lvls else 0
        b_top = int(sum(q for _, q in bid_lvls))
        a_top = int(sum(q for _, q in ask_lvls))

        if bb is not None and ba is not None:
            mid = 0.5 * (bb + ba)
            spread = ba - bb
            spread_bps = (spread / mid * 10_000.0) if mid > 0 else None
        else:
            mid = bb if bb is not None else ba
            spread = None
            spread_bps = None

        tot_top = b_top + a_top
        obi = ((b_top - a_top) / tot_top) if tot_top > 0 else 0.0

        return OrderBookSnapshot(
            ticker=self.ticker,
            best_bid=bb,
            best_ask=ba,
            mid_price=mid,
            spread_vnd=spread,
            spread_bps=spread_bps,
            bid_depth_l1=b_l1,
            ask_depth_l1=a_l1,
            bid_depth_top_k=b_top,
            ask_depth_top_k=a_top,
            order_book_imbalance=obi,
            bid_levels=bid_lvls,
            ask_levels=ask_lvls,
        )


@dataclass
class InventoryLot:
    """Single FIFO inventory lot tracking acquisition session & cost basis."""

    session_idx: int
    qty: int
    cost_price_vnd: float


class InventoryLedger:
    """Honest FIFO PnL & inventory tracker across T+2.5 HOSE lots or intraday quotes."""

    def __init__(self, initial_cash_vnd: float, min_holding_sessions: int = 3):
        self.initial_cash_vnd = float(initial_cash_vnd)
        self.cash_vnd = float(initial_cash_vnd)
        self.min_holding_sessions = int(min_holding_sessions)
        self.lots: Dict[str, Deque[InventoryLot]] = {}
        self.realized_pnl_vnd: float = 0.0
        self.total_fees_vnd: float = 0.0
        self.total_notional_vnd: float = 0.0

    def position_qty(self, ticker: str) -> int:
        q = self.lots.get(ticker)
        return int(sum(lot.qty for lot in q)) if q else 0

    def sellable_qty(self, ticker: str, current_session_idx: int) -> int:
        q = self.lots.get(ticker)
        if not q:
            return 0
        return int(
            sum(
                lot.qty
                for lot in q
                if (current_session_idx - lot.session_idx) >= self.min_holding_sessions
            )
        )

    def record_buy(
        self,
        ticker: str,
        fills: List[Fill],
        session_idx: int,
        fee_rate: float = 0.0,
    ) -> Tuple[int, float, float]:
        """Record filled buy quantity into FIFO lots and deduct cash + fees."""
        total_qty = sum(f.qty for f in fills)
        if total_qty <= 0:
            return 0, 0.0, 0.0
        gross_notional = sum(f.notional_vnd for f in fills)
        fee = gross_notional * float(fee_rate)
        vwap = gross_notional / total_qty
        # Amortize explicit fee cleanly into lot basis or track separate realized fees
        if ticker not in self.lots:
            self.lots[ticker] = deque()
        self.lots[ticker].append(InventoryLot(session_idx=session_idx, qty=total_qty, cost_price_vnd=vwap))
        self.cash_vnd -= gross_notional + fee
        self.total_fees_vnd += fee
        self.realized_pnl_vnd -= fee
        self.total_notional_vnd += gross_notional
        return total_qty, gross_notional, fee

    def record_sell(
        self,
        ticker: str,
        fills: List[Fill],
        session_idx: int,
        fee_rate: float = 0.0,
    ) -> Tuple[int, float, float]:
        """Consume eligible FIFO lots, credit cash, and book realized PnL honestly."""
        total_qty = sum(f.qty for f in fills)
        if total_qty <= 0:
            return 0, 0.0, 0.0

        gross_notional = sum(f.notional_vnd for f in fills)
        fee = gross_notional * float(fee_rate)
        vwap = gross_notional / total_qty

        rem = total_qty
        cost_basis_sold = 0.0
        q = self.lots.get(ticker, deque())
        kept: Deque[InventoryLot] = deque()

        while q:
            lot = q.popleft()
            if rem > 0 and (session_idx - lot.session_idx) >= self.min_holding_sessions:
                take = min(rem, lot.qty)
                cost_basis_sold += take * lot.cost_price_vnd
                rem -= take
                if lot.qty > take:
                    kept.append(InventoryLot(lot.session_idx, lot.qty - take, lot.cost_price_vnd))
            else:
                kept.append(lot)

        self.lots[ticker] = kept
        self.cash_vnd += gross_notional - fee
        self.total_fees_vnd += fee
        self.total_notional_vnd += gross_notional
        self.realized_pnl_vnd += (gross_notional - cost_basis_sold - fee)
        return total_qty, gross_notional, fee

    def inventory_value_vnd(self, mark_prices_vnd: Dict[str, float]) -> float:
        total = 0.0
        for ticker, q in self.lots.items():
            sh = sum(lot.qty for lot in q)
            if sh > 0:
                px = float(mark_prices_vnd.get(ticker, 0.0))
                if math.isfinite(px) and px > 0:
                    total += sh * px
        return total

    def unrealized_pnl_vnd(self, mark_prices_vnd: Dict[str, float]) -> float:
        pnl = 0.0
        for ticker, q in self.lots.items():
            px = float(mark_prices_vnd.get(ticker, 0.0))
            if not (math.isfinite(px) and px > 0):
                continue
            for lot in q:
                pnl += lot.qty * (px - lot.cost_price_vnd)
        return pnl

    def equity_vnd(self, mark_prices_vnd: Dict[str, float]) -> float:
        return self.cash_vnd + self.inventory_value_vnd(mark_prices_vnd)
