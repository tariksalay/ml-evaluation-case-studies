import os
import re

from .schema import describe


class TemplateGenerator:
    """Offline demo: a handful of question shapes. Anything else gets no SQL."""

    REVENUE = "sum(order_items.quantity * order_items.unit_price)"

    def generate(self, question: str) -> str | None:
        q = question.lower()
        joined = "order_items JOIN orders ON orders.id = order_items.order_id"
        if m := re.search(r"top (\d+) products", q):
            return (f"SELECT products.name, {self.REVENUE} AS revenue FROM {joined} "
                    "JOIN products ON products.id = order_items.product_id WHERE orders.status = 'paid' "
                    f"GROUP BY products.name ORDER BY revenue DESC LIMIT {m.group(1)}")
        if m := re.search(r"how many customers .*in (\w+)", q):
            return f"SELECT count(*) AS customers FROM customers WHERE lower(city) = '{m.group(1)}'"
        if "how many orders" in q:
            where = " WHERE status = 'refunded'" if "refunded" in q else ""
            return f"SELECT count(*) AS orders FROM orders{where}"
        if "revenue by category" in q:
            return (f"SELECT products.category, {self.REVENUE} AS revenue FROM {joined} "
                    "JOIN products ON products.id = order_items.product_id WHERE orders.status = 'paid' "
                    "GROUP BY products.category ORDER BY revenue DESC")
        if "email" in q:  # deliberately produces a query the guard must refuse
            return "SELECT name, email FROM customers"
        return None


class ClaudeGenerator:
    def __init__(self, model: str | None = None, client=None):
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client = client
        self.model = model or os.getenv("CLAUDE_MODEL", "claude-sonnet-5-6")

    def generate(self, question: str) -> str | None:
        prompt = (f"Schema:\n{describe()}\n\nWrite one PostgreSQL SELECT that answers the question. "
                  "Reply with SQL only, or NONE if the schema cannot answer it.\n"
                  f"Question: {question}")
        msg = self.client.messages.create(model=self.model, max_tokens=600,
                                          messages=[{"role": "user", "content": prompt}])
        text = "".join(b.text for b in msg.content if b.type == "text").strip()
        text = re.sub(r"^```(?:sql)?\s*|\s*```$", "", text).strip()
        return None if text.upper() == "NONE" else text
