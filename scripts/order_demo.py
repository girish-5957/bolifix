"""An in-memory order draft consumes one speaker-confirmed quantity. No checkout."""

import asyncio
import json
from dataclasses import dataclass

from websockets.asyncio.client import connect


@dataclass
class OrderDraft:
    quantity: int | None = None

    def apply(self, decision, expected):
        candidate = decision.get("candidate")
        if (
            self.quantity is not None
            or decision.get("state") != "confirmed"
            or decision.get("scope") != "quantity"
            or decision.get("action_allowed") is not True
            or candidate != expected
            or not isinstance(candidate, str)
            or not candidate.isascii()
            or not candidate.isdecimal()
            or len(candidate) > 2
            or not 1 <= int(candidate) <= 99
        ):
            raise ValueError("Hold for manual review")
        self.quantity = int(candidate)


async def run():
    cart = OrderDraft()
    async with connect("ws://127.0.0.1:8101/v2/session") as ws:
        await ws.send(
            json.dumps(
                {"text": "Paanch nahi, pandrah packet chahiye", "other": "Five packets"}
            )
        )
        response = json.loads(await ws.recv())
        while response["state"] == "clarify":
            reply = input(response["question"] + " ")
            await ws.send(json.dumps({"op": "reply", "value": reply}))
            response = json.loads(await ws.recv())
        if response["state"] != "verify" or response["scope"] != "quantity":
            print("On hold. Draft unchanged.")
            return
        proposed = response["candidate"]
        if (
            input(f"Use {proposed} packets in this demo draft? Type yes to confirm. ")
            .strip()
            .lower()
            != "yes"
        ):
            print("Rejected. Draft unchanged.")
            return
        await ws.send(
            json.dumps({"op": "confirm", "value": proposed, "verified": True})
        )
        cart.apply(json.loads(await ws.recv()), proposed)
        print(f"Draft updated to {cart.quantity} packets. No order was submitted.")


if __name__ == "__main__":
    asyncio.run(run())
