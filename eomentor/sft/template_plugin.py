"""Register the Swift training templates for supervising individual decisions in a grounding trajectory."""

import copy

from swift.template import register_template
from swift.template.templates.qwen import Qwen3_5Template, QwenTemplateMeta

TEMPLATE_NAME = "eomentor_qwen3_5_onprefix"
PREFIX = "<think>\n"


def decision_items(row):
    """Split a trajectory by assistant decision and mask earlier assistant outputs."""
    source_id = row.get("id", "trajectory")
    starts = [i for i, message in enumerate(row["messages"]) if message["role"] == "assistant"]
    for turn, start in enumerate(starts):
        end = start + 1
        while end < len(row["messages"]) and row["messages"][end]["role"] == "tool_call":
            end += 1
        messages = copy.deepcopy(row["messages"][:end])
        for index, message in enumerate(messages):
            if message["role"] in ("assistant", "tool_call"):
                message["loss"] = index >= start
                message.pop("loss_scale", None)
        image_count = sum(message["content"].count("<image>") for message in messages)
        if image_count > len(row["images"]):
            raise ValueError("More image placeholders than trajectory images")
        item = {
            "id": f"{source_id}::on-turn{turn}",
            "source_id": source_id,
            "target_turn": turn,
            "messages": messages,
            "images": row["images"][:image_count],
            "chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": True},
        }
        if "tools" in row:
            item["tools"] = copy.deepcopy(row["tools"])
        bbox_count = sum(message["content"].count("<bbox>") for message in messages)
        if bbox_count:
            objects = {
                key: copy.deepcopy(value)
                for key, value in (row.get("objects") or {}).items()
                if value is not None
            }
            if len(objects.get("bbox", [])) != bbox_count:
                raise ValueError("Answer box placeholder and metadata counts differ")
            if any(index >= image_count for index in objects.get("image_id", [])):
                raise ValueError("Answer references an image not yet observed")
            item["objects"] = objects
        yield item


class OnPrefixTemplate(Qwen3_5Template):
    def _swift_prepare_inputs(self, inputs):

        super()._swift_prepare_inputs(inputs)
        if not self.is_training:
            return
        if inputs.chat_template_kwargs.get("enable_thinking") is not True:
            raise ValueError("Training requires explicit thinking-on examples")
        assistants = [message for message in inputs.messages if message["role"] == "assistant"]
        if not assistants:
            raise ValueError("Missing current assistant supervision")
        for message in assistants[:-1]:
            loss = message.get("loss")
            if loss is not False and not (
                isinstance(loss, list) and loss and all(value is False for value in loss)
            ):
                raise ValueError("Mask earlier assistant messages before encoding each decision")
        target = assistants[-1]
        content = target["content"]
        if isinstance(content, list) and all(isinstance(part, str) for part in content):
            content = "".join(content)
        if not isinstance(content, str) or not content.startswith(PREFIX):
            raise ValueError("Current answer is missing its native thinking-on prefix")

        target["content"] = [PREFIX, content[len(PREFIX) :]]
        target["loss"] = [False, True]
        target.pop("loss_scale", None)


register_template(
    QwenTemplateMeta(
        TEMPLATE_NAME,
        template_cls=OnPrefixTemplate,
        default_system=None,
        thinking_prefix=PREFIX,
        non_thinking_prefix="<think>\n\n</think>\n\n",
        agent_template="qwen3_5",
        is_thinking=True,
    )
)


TRAJECTORY_TEMPLATE_NAME = "eomentor_qwen3_5_onprefix_trajectory"


# Keep trajectories intact in the dataset; expand their decisions into separate sequences at collation time.
class OnPrefixTrajectoryTemplate(OnPrefixTemplate):
    def encode(self, inputs, return_template_inputs=False, return_length=False):
        if not self.is_training:
            return super().encode(inputs, return_template_inputs, return_length)
        if self.packing:
            raise ValueError("Packing across trajectories is unsupported; use the padding-free collator")
        if not isinstance(inputs, dict):
            raise ValueError("Expected the raw trajectory dictionary")
        decisions = []
        for item in decision_items(inputs):
            encoded = super().encode(item, return_template_inputs, return_length)

            encoded.pop("_extra_kwargs", None)
            decisions.append(encoded)
        if not decisions:
            raise ValueError("Trajectory contains no assistant decision")

        result = dict(decisions[-1])
        result["_on_decisions"] = decisions
        if return_length:
            result["lengths"] = [len(decision["input_ids"]) for decision in decisions]
        return result

    def data_collator(self, batch, *, padding_to=None):
        if not self.is_training:
            return super().data_collator(batch, padding_to=padding_to)
        if not all("_on_decisions" in row for row in batch):
            raise ValueError("Missing trajectory decisions: use remove_unused_columns=false")
        decisions = [decision for row in batch for decision in row["_on_decisions"]]

        return super().data_collator(decisions, padding_to=padding_to)


register_template(
    QwenTemplateMeta(
        TRAJECTORY_TEMPLATE_NAME,
        template_cls=OnPrefixTrajectoryTemplate,
        default_system=None,
        thinking_prefix=PREFIX,
        non_thinking_prefix="<think>\n\n</think>\n\n",
        agent_template="qwen3_5",
        is_thinking=True,
    )
)
