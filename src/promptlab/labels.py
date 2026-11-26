"""SupportDesk label space: 20 in-scope BANKING77 intents in 5 confusable clusters, plus `other`.

`other` means: a valid banking request that is NOT one of the 20 supported intents. It is a
real class (scored like any other), and is deliberately NOT the same thing as abstention or
as an invalid output. Its members are drawn from 20 held-out BANKING77 intents, several of
which are close neighbours of in-scope intents (hard negatives).
"""

from __future__ import annotations

CLUSTERS: dict[str, list[str]] = {
    "transfers": ["pending_transfer", "failed_transfer", "declined_transfer", "transfer_not_received_by_recipient"],
    "card_payments": ["pending_card_payment", "declined_card_payment", "card_payment_not_recognised", "transaction_charged_twice"],
    "top_ups": ["pending_top_up", "top_up_failed", "top_up_reverted", "top_up_limits"],
    "fees": ["card_payment_fee_charged", "transfer_fee_charged", "cash_withdrawal_charge", "exchange_charge"],
    "card_security": ["lost_or_stolen_card", "compromised_card", "card_swallowed", "card_not_working"],
}
IN_SCOPE: list[str] = [lab for labs in CLUSTERS.values() for lab in labs]
OTHER = "other"
LABELS: list[str] = IN_SCOPE + [OTHER]

OTHER_INTENTS: list[str] = [
    "cancel_transfer", "balance_not_updated_after_bank_transfer", "top_up_by_bank_transfer_charge",
    "top_up_by_card_charge", "topping_up_by_card", "extra_charge_on_statement",
    "card_payment_wrong_exchange_rate", "cash_withdrawal_not_recognised", "declined_cash_withdrawal",
    "pending_cash_withdrawal", "request_refund", "Refund_not_showing_up", "change_pin", "pin_blocked",
    "exchange_rate", "get_physical_card", "card_arrival", "terminate_account", "edit_personal_details",
    "verify_my_identity",
]

INVALID = "INVALID"   # output could not be parsed into a valid label (counted wrong everywhere)
BLOCKED = "BLOCKED"   # request refused by an input guardrail before reaching the model (counted wrong)

# Label guide written by the project author from the intent names and sample queries.
# BANKING77 ships no official definitions, so these are part of the prompt under test (layer t2).
DEFINITIONS: dict[str, str] = {
    "pending_transfer": "a bank transfer the customer sent is still pending / not completed yet",
    "failed_transfer": "a transfer failed or was rejected after being attempted",
    "declined_transfer": "a transfer was declined or will not go through when attempted",
    "transfer_not_received_by_recipient": "the money sent has not arrived with the recipient, or asks how long a transfer takes to arrive",
    "pending_card_payment": "a card payment is still showing as pending or is stuck processing",
    "declined_card_payment": "a card payment was declined or the card was refused at a merchant",
    "card_payment_not_recognised": "a card payment on the statement or app that the customer does not recognise or did not make",
    "transaction_charged_twice": "the customer was charged twice (duplicate charge) for the same purchase",
    "pending_top_up": "a top-up to the account is still pending or not yet completed",
    "top_up_failed": "a top-up attempt failed or was denied",
    "top_up_reverted": "a top-up was reversed, cancelled by the system, or the topped-up money disappeared",
    "top_up_limits": "asks about the limits on topping up the account",
    "card_payment_fee_charged": "an unexpected fee was charged on a card payment",
    "transfer_fee_charged": "an unexpected fee was charged on a transfer",
    "cash_withdrawal_charge": "a fee was charged for withdrawing cash at an ATM",
    "exchange_charge": "a fee or charge related to exchanging currencies",
    "lost_or_stolen_card": "the physical card was lost or stolen",
    "compromised_card": "someone may have used the card or its details without permission (fraud), as opposed to physical loss",
    "card_swallowed": "the ATM kept or swallowed the card",
    "card_not_working": "the card has stopped working or is broken, without a more specific cause",
    "other": "a valid banking request that is none of the intents above",
}
assert set(DEFINITIONS) == set(LABELS)
