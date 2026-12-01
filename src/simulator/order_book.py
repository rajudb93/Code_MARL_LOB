"""Single-asset limit order book with strict price-time priority.

Each side keeps a dict ``price -> PriceLevel`` plus an ascending sorted list of
active prices. A ``PriceLevel`` stores its orders in an insertion-ordered dict,
so the FIFO queue supports O(1) cancellation by order id.

Matching rules:
- An incoming order matches against the best opposite price first (price
  priority) and, within a price level, against the earliest order first (time
  priority).
- Trades execute at the resting (maker) order's price.
- A limit order's unfilled remainder rests in the book. A market order's
  unfilled remainder is discarded (immediate-or-cancel semantics).
- Reducing the quantity of a resting order at the same price keeps its queue
  position. Changing its price or increasing its quantity moves it to the back
  of the queue (it may then also match, if the new price crosses the spread).
"""

from __future__ import annotations

from bisect import bisect_left, insort

from src.simulator.orders import InvalidOrderError, Order, OrderType, Side, Trade


class PriceLevel:
    """FIFO queue of resting orders at a single price."""

    __slots__ = ("price", "orders", "volume")

    def __init__(self, price: int) -> None:
        self.price = price
        self.orders: dict[int, Order] = {}
        self.volume = 0

    def append(self, order: Order) -> None:
        self.orders[order.order_id] = order
        self.volume += order.quantity

    def remove(self, order: Order) -> None:
        del self.orders[order.order_id]
        self.volume -= order.quantity

    def head(self) -> Order:
        return next(iter(self.orders.values()))

    def __len__(self) -> int:
        return len(self.orders)


class OrderBook:
    """Continuous double auction order book for one instrument."""

    def __init__(self, tick_size: int = 1) -> None:
        if tick_size <= 0:
            raise ValueError("tick_size must be a positive integer number of cents")
        self.tick_size = tick_size
        self._levels: dict[Side, dict[int, PriceLevel]] = {Side.BUY: {}, Side.SELL: {}}
        self._prices: dict[Side, list[int]] = {Side.BUY: [], Side.SELL: []}
        self._orders: dict[int, Order] = {}
        self._next_order_id = 1

    # ------------------------------------------------------------------ queries
    def best_bid(self) -> int | None:
        prices = self._prices[Side.BUY]
        return prices[-1] if prices else None

    def best_ask(self) -> int | None:
        prices = self._prices[Side.SELL]
        return prices[0] if prices else None

    def best_price(self, side: Side) -> int | None:
        return self.best_bid() if side is Side.BUY else self.best_ask()

    def mid_price(self) -> float | None:
        bid, ask = self.best_bid(), self.best_ask()
        if bid is None or ask is None:
            return None
        return (bid + ask) / 2.0

    def spread(self) -> int | None:
        bid, ask = self.best_bid(), self.best_ask()
        if bid is None or ask is None:
            return None
        return ask - bid

    def volume_at(self, side: Side, price: int) -> int:
        level = self._levels[side].get(price)
        return level.volume if level else 0

    def depth(self, levels: int = 5) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        """Top ``levels`` aggregated (price, volume) pairs, best first, for bids and asks."""
        bid_prices = self._prices[Side.BUY][::-1][:levels]
        ask_prices = self._prices[Side.SELL][:levels]
        bids = [(p, self._levels[Side.BUY][p].volume) for p in bid_prices]
        asks = [(p, self._levels[Side.SELL][p].volume) for p in ask_prices]
        return bids, asks

    def queue(self, side: Side, price: int) -> list[Order]:
        """Resting orders at a price in time-priority order (earliest first)."""
        level = self._levels[side].get(price)
        return list(level.orders.values()) if level else []

    def imbalance(self, levels: int = 5) -> float:
        """Depth imbalance (bid - ask) / (bid + ask) over the top ``levels`` levels, in [-1, 1]."""
        bid = sum(self._levels[Side.BUY][p].volume for p in self._prices[Side.BUY][-levels:])
        ask = sum(self._levels[Side.SELL][p].volume for p in self._prices[Side.SELL][:levels])
        total = bid + ask
        return 0.0 if total == 0 else (bid - ask) / total

    def get_order(self, order_id: int) -> Order | None:
        return self._orders.get(order_id)

    def __contains__(self, order_id: int) -> bool:
        return order_id in self._orders

    @property
    def num_resting_orders(self) -> int:
        return len(self._orders)

    # ---------------------------------------------------------------- mutations
    def new_order_id(self) -> int:
        order_id = self._next_order_id
        self._next_order_id += 1
        return order_id

    def submit_limit(
        self, agent_id: int, side: Side, quantity: int, price: int, time: int
    ) -> tuple[Order, list[Trade]]:
        """Submit a limit order. Returns the order (remaining quantity may be 0) and its fills."""
        self._validate_quantity(quantity)
        self._validate_price(price)
        order = Order(
            order_id=self.new_order_id(),
            agent_id=agent_id,
            side=Side(side),
            price=price,
            quantity=quantity,
            original_quantity=quantity,
            submit_time=time,
            entry_time=time,
            order_type=OrderType.LIMIT,
        )
        trades = self._match(order, price, time)
        if order.quantity > 0:
            self._rest(order)
        return order, trades

    def submit_market(
        self, agent_id: int, side: Side, quantity: int, time: int
    ) -> tuple[Order, list[Trade]]:
        """Submit a market order. Any quantity that cannot be filled is discarded."""
        self._validate_quantity(quantity)
        order = Order(
            order_id=self.new_order_id(),
            agent_id=agent_id,
            side=Side(side),
            price=None,
            quantity=quantity,
            original_quantity=quantity,
            submit_time=time,
            entry_time=time,
            order_type=OrderType.MARKET,
        )
        trades = self._match(order, None, time)
        return order, trades

    def cancel(self, order_id: int) -> Order | None:
        """Remove a resting order. Returns it, or ``None`` if it is not resting."""
        order = self._orders.get(order_id)
        if order is None:
            return None
        self._unrest(order)
        return order

    def modify(
        self,
        order_id: int,
        time: int,
        new_quantity: int | None = None,
        new_price: int | None = None,
    ) -> tuple[Order | None, list[Trade]]:
        """Modify a resting order's remaining quantity and/or price.

        ``new_quantity`` is the new *remaining* quantity. A value of 0 cancels the
        order. Returns ``(None, [])`` if the order is not resting.
        """
        order = self._orders.get(order_id)
        if order is None:
            return None, []
        quantity = order.quantity if new_quantity is None else new_quantity
        price = order.price if new_price is None else new_price
        if quantity < 0:
            raise InvalidOrderError("new_quantity must be non-negative")
        if quantity == 0:
            self._unrest(order)
            order.quantity = 0
            return order, []
        self._validate_price(price)

        if price == order.price and quantity <= order.quantity:
            # Pure size reduction: keep queue position.
            level = self._levels[order.side][order.price]
            level.volume -= order.quantity - quantity
            order.quantity = quantity
            return order, []

        # Price change or size increase: lose time priority, possibly match.
        self._unrest(order)
        order.price = price
        order.quantity = quantity
        order.original_quantity = max(order.original_quantity, quantity)
        order.entry_time = time
        trades = self._match(order, price, time)
        if order.quantity > 0:
            self._rest(order)
        return order, trades

    # ---------------------------------------------------------------- internals
    def _validate_quantity(self, quantity: int) -> None:
        if not isinstance(quantity, int) or isinstance(quantity, bool) or quantity <= 0:
            raise InvalidOrderError(f"quantity must be a positive int, got {quantity!r}")

    def _validate_price(self, price: int) -> None:
        if not isinstance(price, int) or isinstance(price, bool) or price <= 0:
            raise InvalidOrderError(f"price must be a positive int, got {price!r}")
        if price % self.tick_size != 0:
            raise InvalidOrderError(f"price {price} is not a multiple of tick size {self.tick_size}")

    def _rest(self, order: Order) -> None:
        levels = self._levels[order.side]
        level = levels.get(order.price)
        if level is None:
            level = PriceLevel(order.price)
            levels[order.price] = level
            insort(self._prices[order.side], order.price)
        level.append(order)
        self._orders[order.order_id] = order

    def _unrest(self, order: Order) -> None:
        levels = self._levels[order.side]
        level = levels[order.price]
        level.remove(order)
        del self._orders[order.order_id]
        if not level.orders:
            del levels[order.price]
            prices = self._prices[order.side]
            del prices[bisect_left(prices, order.price)]

    def _match(self, taker: Order, limit: int | None, time: int) -> list[Trade]:
        trades: list[Trade] = []
        contra = taker.side.opposite
        levels = self._levels[contra]
        prices = self._prices[contra]
        is_buy = taker.side is Side.BUY
        while taker.quantity > 0 and prices:
            best = prices[0] if is_buy else prices[-1]
            if limit is not None and (best > limit if is_buy else best < limit):
                break
            level = levels[best]
            orders = level.orders
            while taker.quantity > 0 and orders:
                maker = next(iter(orders.values()))
                qty = taker.quantity if taker.quantity < maker.quantity else maker.quantity
                maker.quantity -= qty
                taker.quantity -= qty
                level.volume -= qty
                trades.append(
                    Trade(
                        time=time,
                        price=best,
                        quantity=qty,
                        maker_order_id=maker.order_id,
                        taker_order_id=taker.order_id,
                        maker_agent_id=maker.agent_id,
                        taker_agent_id=taker.agent_id,
                        aggressor=taker.side,
                    )
                )
                if maker.quantity == 0:
                    del orders[maker.order_id]
                    del self._orders[maker.order_id]
            if not orders:
                del levels[best]
                if is_buy:
                    del prices[0]
                else:
                    prices.pop()
        return trades
