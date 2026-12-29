"""A stock market for the board: fictional companies, play money, real rules.

Every price here is invented. The companies do not exist, the money is not
money, and nothing in this file touches a real exchange or knows anything
about one. It is a BBS door in the tradition of the 1980s market games, and
it is written to be fun and fair rather than instructive about investing.
That is stated on the caller's screen too, not only here, because a
convincing ticker is exactly the sort of thing someone could mistake for a
quote.

What makes it worth building properly:

* **One market, shared.** Prices come from a seeded walk over the day
  number, so every caller who looks on the same day sees the same price.
  A market where each player has their own prices is a slot machine.
* **Causes, not noise.** Each day draws news from the same seed, and the
  news is what moves the price. A caller can read why MIDLAND STEEL fell
  rather than watching a number jitter.
* **Trades between callers.** Buying from the market is a transaction with
  nobody. An offer another caller can accept is the part that makes this a
  bulletin board rather than a single-player game.

Money is held in whole cents to keep arithmetic exact; prices are quoted in
cents too. Floating-point money in a ledger people care about is a bug
waiting for someone to notice.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

#: What a new trader is given. Play money, in cents.
OPENING_BALANCE = 10_000_00

#: The house takes a cut of every market order, as it always did.
COMMISSION = 25_00

#: Fictional, and recognisably so. A market game with real tickers invites
#: exactly the confusion this is trying to avoid.
COMPANIES = (
    ("MBRN", "MOTHERBRAIN COMPUTING", "tech", 4250, 9),
    ("ANSI", "ANSI GRAPHICS LTD", "tech", 1875, 11),
    ("MDST", "MIDLAND STEEL", "heavy", 3100, 5),
    ("ACME", "ACME GENERAL", "heavy", 6400, 4),
    ("ZORB", "ZORBCO CHEMICALS", "heavy", 890, 14),
    ("TELE", "TELEPHONE & CABLE", "utility", 5550, 3),
    ("GRID", "NATIONAL GRID POWER", "utility", 7200, 2),
    ("WYRM", "WYRM ENTERTAINMENT", "leisure", 1240, 16),
    ("DINR", "THE ALL-NIGHT DINER", "leisure", 640, 12),
    ("QUIL", "QUILL & PARCHMENT", "leisure", 2080, 7),
)

#: Headlines that move a sector, and by how much, in tenths of a percent.
#: Drawn per day from the day's own seed, so the move and its reason come
#: from one roll and cannot disagree.
NEWS = (
    ("tech", +85, "A new home computer sells out before lunch."),
    ("tech", -70, "A famous demo crashes live on television."),
    ("tech", +40, "Modem prices fall again."),
    ("heavy", +60, "A shipbuilding contract lands."),
    ("heavy", -75, "A strike closes two plants."),
    ("heavy", +30, "Ore comes in cheaper than forecast."),
    ("utility", +25, "A cold snap drives demand."),
    ("utility", -35, "Regulators query the tariff."),
    ("leisure", +90, "A tie-in novel tops the charts."),
    ("leisure", -65, "A wet bank holiday empties the arcades."),
    ("leisure", +45, "The diner opens a second branch."),
    ("", 0, "A quiet day. The tape barely moves."),
)


def pennies(cents: int) -> str:
    """Money as people write it. Exact, because this is a ledger."""
    sign = "-" if cents < 0 else ""
    cents = abs(int(cents))
    return f"{sign}${cents // 100:,}.{cents % 100:02d}"


# ---- the market ------------------------------------------------------------

def ticker_names() -> dict:
    return {row[0]: row[1] for row in COMPANIES}


def company(ticker: str):
    for row in COMPANIES:
        if row[0] == ticker.upper():
            return row
    return None


def headline(day: int) -> tuple:
    """The day's news. The same day always has the same news."""
    return NEWS[random.Random(f"news-{day}").randrange(len(NEWS))]


#: The walk so far, per ticker, extended as the days are asked for.
#: Without this every quote re-walked from day zero: at a real epoch day
#: number (around 20,800) one price took forty seconds and a market screen
#: would have taken over an hour. The walk is deterministic, so remembering
#: it changes nothing except how long it takes.
_WALK: dict = {}


def price(ticker: str, day: int) -> int:
    """What one share costs on `day`, in cents.

    A walk rather than a fresh draw: a market that forgets yesterday is a
    dice game. Each day nudges the price by its own small random step plus
    whatever the news did to its sector, and the whole path is replayable
    from the ticker and the day, so every caller sees one market and the
    chart agrees with the quote.
    """
    found = company(ticker)
    if found is None:
        return 0
    code, _name, sector, base, volatility = found
    day = max(0, int(day))

    path = _WALK.setdefault(code, [])
    if len(path) > day:
        return path[day]

    # Carry on from where the walk got to rather than starting again.
    value = float(path[-1]) if path else None
    for step in range(len(path), day + 1):
        if value is None:
            value = float(base)
        rng = random.Random(f"{code}-{step}")
        drift = rng.uniform(-volatility, volatility) / 100.0
        sector_news, move, _text = headline(step)
        if sector_news == sector:
            drift += move / 1000.0
        value *= 1.0 + drift
        # A floor, so nothing is ever quoted at nothing and the arithmetic
        # elsewhere never divides by zero.
        value = max(value, 25.0)
        path.append(int(round(value)))
        value = float(path[-1])
    return path[day]


def history(ticker: str, day: int, days: int = 14) -> list:
    """The last `days` closes, oldest first."""
    first = max(0, day - days + 1)
    return [price(ticker, d) for d in range(first, day + 1)]


def change(ticker: str, day: int) -> tuple:
    """(difference in cents, tenths of a percent) against yesterday."""
    if day <= 0:
        return 0, 0
    now, before = price(ticker, day), price(ticker, day - 1)
    if before == 0:
        return 0, 0
    return now - before, int(round((now - before) * 1000 / before))


SPARK = "▁▂▃▄▅▆▇█"


def spark(values: list) -> str:
    """A fortnight of closes in one line of text."""
    if not values:
        return ""
    low, high = min(values), max(values)
    if high == low:
        return SPARK[3] * len(values)
    span = high - low
    return "".join(SPARK[min(len(SPARK) - 1,
                             int((v - low) * len(SPARK) / span))]
                   for v in values)


# ---- what a caller owns ----------------------------------------------------

@dataclass
class Trader:
    """One caller's account. Cash in cents, shares by ticker."""

    handle: str = ""
    cash: int = OPENING_BALANCE
    shares: dict = field(default_factory=dict)
    history: list = field(default_factory=list)   # what they did, newest last

    def holding(self, ticker: str) -> int:
        return int(self.shares.get(ticker.upper(), 0))

    def worth(self, day: int) -> int:
        """Cash plus what the shares would fetch at today's quote."""
        return self.cash + sum(price(t, day) * n
                               for t, n in self.shares.items() if n)

    def note(self, text: str) -> None:
        self.history.append(text)
        del self.history[:-40]


@dataclass
class Offer:
    """Shares one caller has put up for another to take.

    The market will always buy and sell at its own price; an offer is how
    two callers agree on a different one. It is the only part of this that
    needs the board to have more than one person on it.
    """

    id: int = 0
    seller: str = ""
    ticker: str = ""
    shares: int = 0
    each: int = 0                 # asking price per share, in cents
    to: str = ""                  # a named caller, or empty for anyone

    @property
    def total(self) -> int:
        return self.shares * self.each

    def describe(self) -> str:
        who = f" to {self.to}" if self.to else ""
        return (f"#{self.id}  {self.seller} offers {self.shares} "
                f"{self.ticker} at {pennies(self.each)} each"
                f" = {pennies(self.total)}{who}")


# ---- the book, on disk -----------------------------------------------------

class Exchange:
    """Everyone's accounts and the open offers, kept as one small file."""

    def __init__(self, directory) -> None:
        self.path = Path(directory) / "exchange.json" if directory else None
        self.traders: dict = {}
        self.offers: list = []
        self.next_id = 1
        #: The day this market opened, as a count of days since the epoch.
        #: Quotes are asked for by days SINCE this, so the numbers stay
        #: small and the walk stays short however long the board runs.
        self.opened = 0
        self.load()

    def today(self) -> int:
        """Which trading day it is for this board: 0 on the day it opened."""
        import time

        now = int(time.time() // 86_400)
        if not self.opened:
            self.opened = now
            self.save()
        return max(0, now - self.opened)

    def load(self) -> None:
        if self.path is None or not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        self.traders = {k: Trader(**v) for k, v in data.get("traders", {}).items()}
        self.offers = [Offer(**o) for o in data.get("offers", [])]
        self.next_id = int(data.get("next_id", 1))
        self.opened = int(data.get("opened", 0))

    def save(self) -> None:
        if self.path is None:
            return
        payload = {"traders": {k: asdict(v) for k, v in self.traders.items()},
                   "offers": [asdict(o) for o in self.offers],
                   "next_id": self.next_id,
                   "opened": self.opened}
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # Written beside and moved, so a crash mid-write cannot leave
            # everybody's holdings as half a file.
            staging = self.path.with_suffix(".part")
            staging.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            staging.replace(self.path)
        except OSError:
            pass

    def trader(self, handle: str) -> Trader:
        who = self.traders.get(handle)
        if who is None:
            who = Trader(handle=handle)
            who.note(f"opened an account with {pennies(OPENING_BALANCE)}")
            self.traders[handle] = who
        return who

    # -- orders --

    def buy(self, handle: str, ticker: str, shares: int, day: int) -> str:
        """Buy at the market price. Returns what to tell the caller."""
        ticker = ticker.upper()
        if company(ticker) is None:
            return f"No such stock: {ticker}"
        if shares <= 0:
            return "How many?"
        quote = price(ticker, day)
        cost = quote * shares + COMMISSION
        who = self.trader(handle)
        if cost > who.cash:
            return (f"That costs {pennies(cost)} including "
                    f"{pennies(COMMISSION)} commission. You have "
                    f"{pennies(who.cash)}.")
        who.cash -= cost
        who.shares[ticker] = who.holding(ticker) + shares
        who.note(f"bought {shares} {ticker} at {pennies(quote)}")
        self.save()
        return (f"Bought {shares} {ticker} at {pennies(quote)} each. "
                f"{pennies(cost)} with commission. "
                f"Cash now {pennies(who.cash)}.")

    def sell(self, handle: str, ticker: str, shares: int, day: int) -> str:
        ticker = ticker.upper()
        if company(ticker) is None:
            return f"No such stock: {ticker}"
        who = self.trader(handle)
        held = who.holding(ticker)
        if shares <= 0:
            return "How many?"
        if shares > held:
            return f"You hold {held} {ticker}, not {shares}."
        quote = price(ticker, day)
        takings = quote * shares - COMMISSION
        who.cash += takings
        who.shares[ticker] = held - shares
        if not who.shares[ticker]:
            del who.shares[ticker]
        who.note(f"sold {shares} {ticker} at {pennies(quote)}")
        self.save()
        return (f"Sold {shares} {ticker} at {pennies(quote)} each. "
                f"{pennies(takings)} after commission. "
                f"Cash now {pennies(who.cash)}.")

    # -- trading between callers --

    def offer(self, handle: str, ticker: str, shares: int, each: int,
              to: str = "") -> str:
        """Put shares up for another caller. They are held until taken."""
        ticker = ticker.upper()
        if company(ticker) is None:
            return f"No such stock: {ticker}"
        who = self.trader(handle)
        if shares <= 0 or each <= 0:
            return "An offer needs a number of shares and a price."
        if shares > who.holding(ticker):
            return f"You hold {who.holding(ticker)} {ticker}, not {shares}."

        # Taken out of the holding now, so the same shares cannot be offered
        # twice over and sold to the market in between.
        who.shares[ticker] = who.holding(ticker) - shares
        if not who.shares[ticker]:
            del who.shares[ticker]

        deal = Offer(id=self.next_id, seller=handle, ticker=ticker,
                     shares=shares, each=each, to=to)
        self.next_id += 1
        self.offers.append(deal)
        who.note(f"offered {shares} {ticker} at {pennies(each)}")
        self.save()
        return f"Offered. {deal.describe()}"

    def withdraw(self, handle: str, offer_id: int) -> str:
        for deal in self.offers:
            if deal.id != offer_id:
                continue
            if deal.seller != handle:
                return "That is not your offer."
            who = self.trader(handle)
            who.shares[deal.ticker] = who.holding(deal.ticker) + deal.shares
            self.offers.remove(deal)
            who.note(f"withdrew offer #{offer_id}")
            self.save()
            return f"Offer #{offer_id} withdrawn. The shares are back."
        return f"No open offer #{offer_id}."

    def accept(self, handle: str, offer_id: int) -> str:
        for deal in self.offers:
            if deal.id != offer_id:
                continue
            if deal.seller == handle:
                return "That is your own offer."
            if deal.to and deal.to != handle:
                return f"Offer #{offer_id} is for {deal.to}."
            buyer = self.trader(handle)
            if deal.total > buyer.cash:
                return (f"That costs {pennies(deal.total)} and you have "
                        f"{pennies(buyer.cash)}.")
            seller = self.trader(deal.seller)
            buyer.cash -= deal.total
            seller.cash += deal.total
            buyer.shares[deal.ticker] = buyer.holding(deal.ticker) + deal.shares
            self.offers.remove(deal)
            buyer.note(f"took offer #{offer_id}: {deal.shares} "
                       f"{deal.ticker} at {pennies(deal.each)}")
            seller.note(f"{handle} took offer #{offer_id}: {deal.shares} "
                        f"{deal.ticker} for {pennies(deal.total)}")
            self.save()
            return (f"Done. {deal.shares} {deal.ticker} from {deal.seller} "
                    f"for {pennies(deal.total)}.")
        return f"No open offer #{offer_id}."

    def open_to(self, handle: str) -> list:
        """Offers this caller could actually take."""
        return [o for o in self.offers
                if o.seller != handle and (not o.to or o.to == handle)]

    def table(self, day: int) -> list:
        """Everyone, richest first. The point of a market on a BBS."""
        rows = [(t.worth(day), t.handle) for t in self.traders.values()]
        rows.sort(reverse=True)
        return rows
