from miles.utils.args.schema import A, Arg, BaseConfig


class PrefillDecodeDisaggregationConfig(BaseConfig):
    prefill_num_servers: A[int | None, Arg(help="Number of prefill servers for disaggregation.")] = None
    pd_pause_mode: A[
        str,
        Arg(
            choices=["in_place", "drain"],
            help=(
                "How a weight sync quiesces prefill/decode engines (--router infera, which holds new calls "
                "meanwhile). Both first let every prefill engine finish its calls and flush its prefix cache. "
                "'in_place' then pauses the decode engines with their calls' KV kept, and those calls decode "
                "their remaining tokens on the new weights. 'drain' waits for every call in flight to finish "
                "on the old weights before the update. Neither aborts a call. Replaces "
                "--pause-generation-mode for disaggregated engines."
            ),
        ),
    ] = "in_place"
    pd_drain_timeout: A[
        float,
        Arg(
            help=(
                "Seconds the drain pause mode waits for the calls in flight to finish. When they have not, "
                "the sync goes on as in_place for the calls left."
            )
        ),
    ] = 600.0
