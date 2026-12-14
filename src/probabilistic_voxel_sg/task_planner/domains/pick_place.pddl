(define (domain pvsg-pick-place)
  (:requirements :adl)

  (:predicates
    (movable ?object)
    (available ?object)
    (can-place-on ?target)
    (can-place-in ?target)
    (openable ?target)
    (open ?target)
    (closed ?target)
    (on ?object ?target)
    (in ?object ?target)
    (holding ?object)
    (hand-empty)
    (priority-before ?earlier ?later)
    (goal-on ?object ?target)
    (goal-in ?object ?target)
    (goal-satisfied ?object)
  )

  (:action pick-up
    :parameters (?object)
    :precondition (and
      (movable ?object)
      (available ?object)
      (hand-empty)
      (forall (?earlier)
        (or (not (priority-before ?earlier ?object)) (goal-satisfied ?earlier)))
      (forall (?source)
        (or
          (not (in ?object ?source))
          (not (openable ?source))
          (open ?source)
        )
      )
    )
    :effect (and
      (holding ?object)
      (not (hand-empty))
      (not (goal-satisfied ?object))
      (forall (?target)
        (when (on ?object ?target)
          (not (on ?object ?target))))
      (forall (?target)
        (when (in ?object ?target)
          (not (in ?object ?target))))
    )
  )

  (:action place-on
    :parameters (?object ?target)
    :precondition (and
      (holding ?object)
      (can-place-on ?target)
    )
    :effect (and
      (on ?object ?target)
      (when (goal-on ?object ?target) (goal-satisfied ?object))
      (not (holding ?object))
      (hand-empty)
    )
  )

  (:action place-in
    :parameters (?object ?target)
    :precondition (and
      (holding ?object)
      (can-place-in ?target)
      (or
        (not (openable ?target))
        (open ?target)
      )
    )
    :effect (and
      (in ?object ?target)
      (when (goal-in ?object ?target) (goal-satisfied ?object))
      (not (holding ?object))
      (hand-empty)
    )
  )

  (:action open
    :parameters (?target)
    :precondition (and
      (openable ?target)
      (closed ?target)
      (hand-empty)
    )
    :effect (and
      (open ?target)
      (not (closed ?target))
    )
  )

  (:action close
    :parameters (?target)
    :precondition (and
      (openable ?target)
      (open ?target)
      (hand-empty)
    )
    :effect (and
      (closed ?target)
      (not (open ?target))
    )
  )
)
