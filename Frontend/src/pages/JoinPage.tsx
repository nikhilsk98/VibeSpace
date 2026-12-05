import { useEffect, useRef } from "react";
import { useNavigate, useParams } from "react-router-dom";
import { ErrorState, Loading } from "@/components/States";
import { useJoinRoom } from "@/hooks/api";

/** Deep link /join/:code: joins the room and opens it. */
export default function JoinPage() {
  const { code = "" } = useParams();
  const join = useJoinRoom();
  const navigate = useNavigate();
  const started = useRef(false);

  useEffect(() => {
    if (started.current) return;
    started.current = true;
    join.mutate(code.toUpperCase(), {
      onSuccess: (room) => navigate(`/rooms/${room.room_id}`, { replace: true }),
    });
  }, [code, join, navigate]);

  if (join.isError) return <ErrorState error={join.error} />;
  return <Loading label="Joining room" />;
}
