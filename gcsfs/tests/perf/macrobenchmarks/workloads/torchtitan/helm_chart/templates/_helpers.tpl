{{- define "torchtitan.validate" -}}
{{- $useDra := not (empty .Values.gpu.rdmaClaimTemplate) -}}
{{- if and $useDra (not (empty .Values.network.gibVersion)) -}}
  {{- fail "gpu.rdmaClaimTemplate and network.gibVersion cannot both be set; clear gpu.rdmaClaimTemplate=\"\" for legacy gIB" -}}
{{- end -}}
{{- if and $useDra .Values.network.hostNetwork -}}
  {{- fail "network.hostNetwork=true pods cannot claim the DRA RDMA devices. Set network.hostNetwork=false, or clear gpu.rdmaClaimTemplate=\"\" for legacy gIB" -}}
{{- end -}}
{{- $ranks := int .Values.workload.ranksPerNode -}}
{{- $gpusPerNode := int .Values.gpu.gpusPerNode -}}
{{- if and .Values.kueueQueue (gt (int .Values.workload.nodes) 1) (lt $ranks $gpusPerNode) -}}
  {{- fail (printf "kueueQueue with workload.nodes > 1 needs full nodes (workload.ranksPerNode=%d is below gpu.gpusPerNode=%d). Kueue topology-aware scheduling packs partial-node pods onto one host and ignores pod anti-affinity" $ranks $gpusPerNode) -}}
{{- end -}}
{{- $nodeSelector := .Values.nodeSelector | default dict -}}
{{- $zoneKey := "topology.kubernetes.io/zone" -}}
{{- if and .Values.zone (hasKey $nodeSelector $zoneKey) -}}
  {{- if ne (toString (index $nodeSelector $zoneKey)) (toString .Values.zone) -}}
    {{- fail (printf "zone=%q conflicts with nodeSelector %s=%q" (toString .Values.zone) $zoneKey (toString (index $nodeSelector $zoneKey))) -}}
  {{- end -}}
{{- end -}}
{{- end -}}

{{- define "torchtitan.masterAddr" -}}
{{- printf "%s-workload-0-0.%s.%s.svc.cluster.local" .Release.Name .Release.Name .Release.Namespace -}}
{{- end -}}
