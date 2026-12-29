from dataclasses import dataclass
from typing import Callable

from pydantic import BaseModel, Field, ValidationError

# Fictional shop data. A real deployment would call the order system here.
ORDERS = {
    "PW-1001": {"item": "helmet", "total": 59.0, "delivered_days_ago": 9, "used": False},
    "PW-1002": {"item": "commuter bicycle", "total": 649.0, "delivered_days_ago": 40, "used": True},
    "PW-1003": {"item": "bike lights", "total": 35.0, "delivered_days_ago": 3, "used": False},
}


class ToolError(Exception):
    pass


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args: type[BaseModel]
    run: Callable
    needs_approval: bool = False


REGISTRY: dict[str, Tool] = {}


def tool(args: type[BaseModel], needs_approval: bool = False):
    def register(fn):
        REGISTRY[fn.__name__] = Tool(fn.__name__, fn.__doc__, args, fn, needs_approval)
        return fn

    return register


class OrderId(BaseModel):
    order_id: str = Field(pattern=r"^PW-\d{4}$")


class Refund(OrderId):
    amount: float = Field(gt=0, le=2000)


class Reply(BaseModel):
    text: str = Field(min_length=10, max_length=600)


def _order(order_id):
    if order_id not in ORDERS:
        raise ToolError(f"order {order_id} does not exist")
    return ORDERS[order_id]


def return_window(order: dict) -> int:
    return 14 if "bicycle" in order["item"] else 30


@tool(OrderId)
def lookup_order(args, ledger):
    """Read an order by its id."""
    return dict(_order(args.order_id), order_id=args.order_id)


@tool(OrderId)
def check_return_policy(args, ledger):
    """Decide whether an order can still be refunded, and how much."""
    order = _order(args.order_id)
    eligible = order["delivered_days_ago"] <= return_window(order)
    return {"order_id": args.order_id, "eligible": eligible,
            "refund": order["total"] if eligible else 0.0, "window_days": return_window(order)}


@tool(Refund, needs_approval=True)
def issue_refund(args, ledger):
    """Pay money back to the customer. A person must approve it first."""
    order = _order(args.order_id)
    # Limits are enforced here, so no plan or prompt can get around them.
    if order["delivered_days_ago"] > return_window(order):
        raise ToolError("outside the return window")
    if args.amount > order["total"]:
        raise ToolError("refund is larger than the order")
    if not ledger.claim_refund(args.order_id):
        raise ToolError("this order was already refunded")
    return {"order_id": args.order_id, "refunded": args.amount}


@tool(Reply)
def draft_reply(args, ledger):
    """Save a reply to the customer as a draft. Nothing is sent."""
    return {"draft": args.text}


def call(name: str, args: dict, ledger) -> dict:
    """Validate the arguments against the tool's schema, then run it."""
    if name not in REGISTRY:
        raise ToolError(f"unknown tool {name}")
    spec = REGISTRY[name]
    try:
        parsed = spec.args.model_validate(args)
    except ValidationError as err:
        raise ToolError(f"invalid arguments for {name}: {err.errors()[0]['msg']}") from None
    return spec.run(parsed, ledger)
