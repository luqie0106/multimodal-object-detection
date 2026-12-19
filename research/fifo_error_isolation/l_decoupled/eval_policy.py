"""Evaluations consume already-completed training artifacts, never block further training."""
class ReleasedEvaluationError(Exception):
    """An actual stage result, physical release, and charged work are independently known."""
    def __init__(self,epoch,proof,reason):
        if proof.get('physically_released') is not True or proof.get('accounting_complete') is not True:
            raise ValueError('a scoped evaluation error cannot carry unknown release/accounting')
        self.result=dict(outcome='EVALUATION_FAILED_RELEASED_NO_RETRY',epoch=epoch,
                         proof=proof,reason=reason)
        super().__init__(reason)

def dispatch_training_then_evals(train_requests, trainings, verified_publish, evaluations, *,
                                archived_evals=None, save_failure=lambda *_:None, after_training=lambda *_:None):
    """Pure orchestration form used for CPU tests of relative order and scope."""
    artefacts=dict(trainings)
    for epoch in train_requests:
        artefacts[epoch]=verified_publish(epoch)
    after_training(artefacts)
    res=dict(archived_evals or {})
    for e,checkpoint in sorted(artefacts.items()):
        if e not in res:
            try:res[e]=evaluations(e,checkpoint)
            except ReleasedEvaluationError as x:
                save_failure(x.result);res[e]=x.result
    return artefacts,res
